"""``ModelClient`` over the Anthropic Messages protocol, pointed at the LLM gateway (plan 1.5).

Ported from GOVERNOR's ``AnthropicClient``, which used the Anthropic SDK
with a provider key from the environment. Here the worker holds no key
(architecture principle 1): the client posts ``/v1/messages`` to the
gateway's LLM listener, which attaches the provider credential. It speaks
the wire protocol over ``httpx2`` instead of the SDK, so no SDK type can
cross the port and nothing retries behind our back: LLM retries belong to
the gateway (decision record 0003, "No client retries").

Translation at the boundary:

- **Names.** Anthropic tool names allow only ``[A-Za-z0-9_-]``, up to 128
  characters. Each request maps its qualified ``target/tool`` names to
  such names (``target__tool``, other characters as ``_``) and maps the
  response's tool calls back. A name the request did not offer comes back
  as the model wrote it, so the runtime refuses it as unknown.
- **Text.** Each section is rendered with
  :func:`~governor_core.types.messages.render_section`, so data is framed
  as data. Tool results go as ``tool_result`` blocks, with the result's
  structured content as JSON when it has no text.
- **Caching.** With ``prompt_cache``, and only for a model whose catalog
  entry accepts cache markers, the last system block and the last tool carry
  ``cache_control`` (GOVERNOR's prompt-caching layout, without moving any
  section out of the system prompt).
- **Thinking.** The request carries the ``thinking`` setting the catalog
  gives the model, if any (:mod:`governor_core.model_catalog`).
- **Cost.** Metered inline from the model catalog, the only price list. A
  model the catalog cannot price is refused before any request.
- **Errors.** Transport errors, non-2xx replies and unreadable bodies raise
  :class:`AnthropicError`, a :class:`~governor_core.ports.model.ModelError`.
  A 4xx reply other than 408, and a model the catalog cannot price, raise
  :class:`AnthropicRequestRefused`, which is also a
  :class:`~governor_core.ports.model.ModelRequestRefused`: the request was
  refused for its own sake, so the worker's circuit breaker does not count it.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable

import httpx2
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from governor_core.model_catalog import (
    ModelCatalog,
    ModelKind,
    UnknownModelError,
    default_model_catalog,
)
from governor_core.ports.model import (
    ModelError,
    ModelRequest,
    ModelRequestRefused,
    ModelResponse,
    StopReason,
)
from governor_core.types.cost import Cost, Usage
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

__all__ = [
    "ANTHROPIC_VERSION",
    "AnthropicError",
    "AnthropicMessagesClient",
    "AnthropicRequestRefused",
    "ToolNames",
]

ANTHROPIC_VERSION = "2023-06-01"
"""The ``anthropic-version`` header the request shapes below follow."""

_CACHE = {"type": "ephemeral"}
_WIRE_NAME_MAX = 128
_NOT_WIRE = re.compile(r"[^A-Za-z0-9_-]")
_TOOL_NAME = re.compile(TOOL_NAME_PATTERN)

_STOP_REASONS = {
    "end_turn": StopReason.END_TURN,
    "stop_sequence": StopReason.END_TURN,
    "tool_use": StopReason.TOOL_USE,
    "max_tokens": StopReason.MAX_TOKENS,
    "refusal": StopReason.REFUSAL,
}


class AnthropicError(ModelError):
    """A Messages call failed. ``status`` is the HTTP status, if a reply came."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        self.status = status
        super().__init__(message)


class AnthropicRequestRefused(AnthropicError, ModelRequestRefused):
    """The gateway or provider refused the request itself (4xx but 408), or the
    model is not in the catalog: not a sign the listener is unhealthy."""


def _refused(status: int) -> bool:
    return 400 <= status < 500 and status != 408


# ----- names ---------------------------------------------------------------------


def _wire_name(name: str) -> str:
    wire = _NOT_WIRE.sub("_", name.replace("/", "__"))
    if len(wire) > _WIRE_NAME_MAX:
        digest = hashlib.sha256(name.encode()).hexdigest()[:8]
        wire = f"{wire[: _WIRE_NAME_MAX - 9]}_{digest}"
    return wire


class ToolNames:
    """The two-way map between one request's tool names and Anthropic's."""

    def __init__(self, names: Iterable[str]) -> None:
        self._to_wire: dict[str, str] = {}
        self._from_wire: dict[str, str] = {}
        for name in names:
            wire = base = _wire_name(name)
            n = 2
            while wire in self._from_wire:
                suffix = f"_{n}"
                wire = f"{base[: _WIRE_NAME_MAX - len(suffix)]}{suffix}"
                n += 1
            self._to_wire[name] = wire
            self._from_wire[wire] = name

    def to_wire(self, name: str) -> str:
        return self._to_wire.get(name) or _wire_name(name)

    def from_wire(self, wire: str) -> str:
        return self._from_wire.get(wire, wire)


# ----- the response, as Anthropic sends it ------------------------------------------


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


# ----- the client ----------------------------------------------------------------------


class AnthropicMessagesClient:
    """Makes one Messages completion per ``complete`` call. Safe to call concurrently.

    ``base_url`` is the LLM listener's (for example
    ``https://agentgateway:8443``). ``http`` is the shared ``httpx2`` client;
    give it the timeouts and CA bundle the deployment needs. ``catalog`` is
    the model catalog; the core's default unless the deployment gives its own,
    which must be the one the engine prices runs with.
    """

    def __init__(
        self, base_url: str, http: httpx2.AsyncClient, *, catalog: ModelCatalog | None = None
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/v1/messages"
        self._http = http
        self._catalog = catalog if catalog is not None else default_model_catalog()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        try:
            entry = self._catalog.require(request.model, ModelKind.CHAT)
        except UnknownModelError as exc:
            raise AnthropicRequestRefused(str(exc)) from None
        cache = request.prompt_cache and entry.capabilities.prompt_caching
        names = ToolNames(tool.name for tool in request.tools)
        body: JsonObject = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": [_message(m, names) for m in request.messages],
        }
        thinking = entry.capabilities.thinking_type()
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

        reply = await self._post(body)
        usage = Usage(
            input_tokens=reply.usage.input_tokens,
            output_tokens=reply.usage.output_tokens,
            cache_write_tokens=reply.usage.cache_creation_input_tokens or 0,
            cache_read_tokens=reply.usage.cache_read_input_tokens or 0,
        )
        return ModelResponse(
            message=_assistant(reply.content, names),
            stop_reason=_STOP_REASONS.get(reply.stop_reason or "", StopReason.OTHER),
            model=reply.model,
            usage=usage,
            cost=Cost(usd=entry.cost_usd(usage), usage=usage),
        )

    async def _post(self, body: JsonObject) -> _WireMessage:
        headers = {"anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}
        try:
            response = await self._http.post(self._url, json=body, headers=headers)
        except httpx2.HTTPError as exc:
            raise AnthropicError(f"the Messages call to {self._url} failed: {exc}") from exc
        if response.status_code // 100 != 2:
            error = AnthropicRequestRefused if _refused(response.status_code) else AnthropicError
            raise error(
                f"the Messages call returned HTTP {response.status_code}: {_error_text(response)}",
                status=response.status_code,
            )
        try:
            return _WireMessage.model_validate_json(response.content)
        except ValidationError as exc:
            raise AnthropicError(
                f"the Messages reply could not be read: {exc}", status=response.status_code
            ) from exc


def _error_text(response: httpx2.Response) -> str:
    try:
        return _WireError.model_validate_json(response.content).error.message or response.text
    except ValidationError:
        return response.text[:500]


_EMPTY_TURN = "(no content)"
"""Stands in for a message with nothing to send: the API refuses empty text blocks."""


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


def _assistant(blocks: Iterable[_WireBlock], names: ToolNames) -> Message:
    content: list[Block] = []
    for block in blocks:
        if block.type == "text" and block.text:
            content.append(Section(text=block.text, source=Source.MODEL))
        elif block.type == "tool_use" and block.id and block.name:
            name = names.from_wire(block.name)
            if not _TOOL_NAME.fullmatch(name):
                raise AnthropicError(f"the model called a tool with an unusable name {name!r}")
            content.append(
                ToolUseBlock(call=ToolCall(id=block.id, name=name, arguments=block.input or {}))
            )
        # Thinking and other block types are not replayed (review queue, 3.2).
    if not content:
        content.append(Section(text="", source=Source.MODEL))
    return Message(role=Role.ASSISTANT, content=tuple(content))
