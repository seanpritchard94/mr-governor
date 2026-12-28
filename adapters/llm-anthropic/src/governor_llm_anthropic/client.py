"""The Anthropic Messages wire protocol, and a ``ModelClient`` that speaks it to the LLM gateway.

Ported from GOVERNOR's ``AnthropicClient`` (plan 1.5), which used the
Anthropic SDK with a provider key from the environment. Here the worker holds
no key (architecture principle 1): the client posts ``/v1/messages`` to the
gateway's LLM listener, which attaches the provider credential. It speaks the
wire protocol over ``httpx2`` instead of the SDK, so no SDK type can cross the
port and nothing retries behind our back (decision record 0003).

:class:`AnthropicMessages` is the protocol half of the Bridge
(:mod:`governor_core.model_bridge`): pure translation, no I/O.

- **Names.** Anthropic tool names allow only ``[A-Za-z0-9_-]``, up to 128
  characters. Each request maps its qualified ``target/tool`` names to such
  names (``target__tool``) and maps the reply's tool calls back.
- **Text.** Each section is rendered with
  :func:`~governor_core.types.messages.render_section`, so data is framed as
  data. Tool results go as ``tool_result`` blocks, with the result's
  structured content as JSON when it has no text.
- **Caching.** With ``prompt_cache``, and only for a model whose catalog entry
  accepts cache markers, the last system block and the last tool carry
  ``cache_control`` (GOVERNOR's prompt-caching layout).
- **Thinking.** The request carries the ``thinking`` setting the catalog gives
  the model, if any. Thinking blocks in a reply are not replayed (review
  queue, 3.2 item 3).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping

import httpx2
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from governor_core.model_bridge import (
    BridgeModelClient,
    Endpoint,
    ToolNames,
    WireFormatError,
    WireReply,
    WireRequest,
)
from governor_core.model_catalog import ModelCapabilities, ModelCatalog
from governor_core.ports.model import ModelRequest, StopReason
from governor_core.types.cost import Usage
from governor_core.types.json import JsonObject
from governor_core.types.messages import (
    Block,
    Message,
    Role,
    Section,
    Source,
    ToolResultBlock,
    ToolUseBlock,
    render_section,
)
from governor_core.types.tools import TOOL_NAME_PATTERN, ToolCall, ToolResult
from governor_llm_anthropic.transport import Httpx2Post

__all__ = [
    "ANTHROPIC_VERSION",
    "MAX_TOOL_NAME",
    "AnthropicMessages",
    "AnthropicMessagesClient",
]

ANTHROPIC_VERSION = "2023-06-01"
"""The ``anthropic-version`` header the request shapes below follow."""

MAX_TOOL_NAME = 128
_CACHE = {"type": "ephemeral"}
_TOOL_NAME = re.compile(TOOL_NAME_PATTERN)
_EMPTY_TURN = "(no content)"
"""Stands in for a message with nothing to send: the API refuses empty text blocks."""

_STOP_REASONS = {
    "end_turn": StopReason.END_TURN,
    "stop_sequence": StopReason.END_TURN,
    "tool_use": StopReason.TOOL_USE,
    "max_tokens": StopReason.MAX_TOKENS,
    "refusal": StopReason.REFUSAL,
}


# ----- the reply, as Anthropic sends it ------------------------------------------


class _WireBlock(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict[str, JsonValue] | None = None


class _WireUsage(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


class _WireMessage(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    model: str = Field(min_length=1)
    content: list[_WireBlock] = []
    stop_reason: str | None = None
    usage: _WireUsage = _WireUsage()


class _WireError(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    class Detail(BaseModel):
        model_config = ConfigDict(extra="ignore", frozen=True)

        type: str = ""
        message: str = ""

    error: Detail = Detail()


# ----- the protocol ----------------------------------------------------------------


class AnthropicMessages:
    """``POST /v1/messages`` (``anthropic-messages``)."""

    name = "anthropic-messages"
    path = "/v1/messages"
    headers: Mapping[str, str] = {
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }

    def encode(self, request: ModelRequest, capabilities: ModelCapabilities) -> WireRequest:
        cache = request.prompt_cache and capabilities.prompt_caching
        names = ToolNames((tool.name for tool in request.tools), max_length=MAX_TOOL_NAME)
        body: JsonObject = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": [_message(m, names) for m in request.messages],
        }
        thinking = capabilities.thinking_type()
        if thinking is not None:
            body["thinking"] = {"type": thinking}
        if request.system:
            system: list[JsonObject] = [
                {"type": "text", "text": render_section(s)} for s in request.system
            ]
            if cache:
                system[-1]["cache_control"] = dict(_CACHE)
            body["system"] = list[JsonValue](system)
        if request.tools:
            tools: list[JsonObject] = [
                {
                    "name": names.to_wire(tool.name),
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in request.tools
            ]
            if cache:
                tools[-1]["cache_control"] = dict(_CACHE)
            body["tools"] = list[JsonValue](tools)
        return WireRequest(body=body, names=names)

    def decode(self, content: bytes, sent: WireRequest) -> WireReply:
        try:
            reply = _WireMessage.model_validate_json(content)
        except ValidationError as exc:
            raise WireFormatError(str(exc)) from exc
        usage = Usage(
            input_tokens=reply.usage.input_tokens,
            output_tokens=reply.usage.output_tokens,
            cache_write_tokens=reply.usage.cache_creation_input_tokens or 0,
            cache_read_tokens=reply.usage.cache_read_input_tokens or 0,
        )
        return WireReply(
            message=_assistant(reply.content, sent.names),
            stop_reason=_STOP_REASONS.get(reply.stop_reason or "", StopReason.OTHER),
            model=reply.model,
            usage=usage,
        )

    def error_text(self, content: bytes) -> str:
        try:
            message = _WireError.model_validate_json(content).error.message
        except ValidationError:
            message = ""
        return message or content.decode("utf-8", "replace")[:500]


class AnthropicMessagesClient(BridgeModelClient):
    """The Bridge client over :class:`AnthropicMessages` and ``httpx2``.

    ``base_url`` is the LLM listener's (for example ``https://agentgateway:4443``).
    ``http`` is the shared ``httpx2`` client, with the timeouts and CA bundle
    the deployment needs.
    """

    def __init__(
        self, base_url: str, http: httpx2.AsyncClient, *, catalog: ModelCatalog | None = None
    ) -> None:
        super().__init__(
            AnthropicMessages(), Endpoint(base_url=base_url), Httpx2Post(http), catalog=catalog
        )


# ----- canonical to wire -------------------------------------------------------------


def _message(message: Message, names: ToolNames) -> JsonObject:
    content: list[JsonValue] = [
        _block(block, names)
        for block in message.content
        if not (isinstance(block, Section) and not block.text)
    ]
    if not content:
        content.append({"type": "text", "text": _EMPTY_TURN})
    return {"role": message.role.value, "content": content}


def _block(block: Block, names: ToolNames) -> JsonObject:
    if isinstance(block, Section):
        return {"type": "text", "text": render_section(block)}
    if isinstance(block, ToolUseBlock):
        return {
            "type": "tool_use",
            "id": block.call.id,
            "name": names.to_wire(block.call.name),
            "input": block.call.arguments,
        }
    return _tool_result(block)


def _tool_result(block: ToolResultBlock) -> JsonObject:
    result: ToolResult = block.result
    text = result.text
    if not text and result.structured_content is not None:
        text = json.dumps(result.structured_content, sort_keys=True)
    wire: JsonObject = {"type": "tool_result", "tool_use_id": block.call_id, "content": text}
    if result.is_error:
        wire["is_error"] = True
    return wire


# ----- wire to canonical -------------------------------------------------------------


def _assistant(blocks: Iterable[_WireBlock], names: ToolNames) -> Message:
    content: list[Block] = []
    for block in blocks:
        if block.type == "text" and block.text:
            content.append(Section(text=block.text, source=Source.MODEL))
        elif block.type == "tool_use" and block.id and block.name:
            name = names.from_wire(block.name)
            if not _TOOL_NAME.fullmatch(name):
                raise WireFormatError(f"the model called a tool with an unusable name {name!r}")
            content.append(
                ToolUseBlock(call=ToolCall(id=block.id, name=name, arguments=block.input or {}))
            )
        # Thinking and other block types are not replayed (review queue, 3.2 item 3).
    if not content:
        content.append(Section(text="", source=Source.MODEL))
    return Message(role=Role.ASSISTANT, content=tuple(content))
