"""The OpenAI Chat Completions wire protocol, and a ``ModelClient`` that speaks it to the LLM gateway.

:class:`OpenAIChat` is the second protocol half of the Bridge
(:mod:`governor_core.model_bridge`, plan 3.1): pure translation, no I/O. The
client posts ``/v1/chat/completions`` to the gateway's LLM listener, which
attaches the provider credential (OpenAI, OpenRouter or any compatible
provider). The worker holds no key. The wire shapes are in
:mod:`governor_llm_openai.wire`.

- **Names.** OpenAI function names allow only ``[A-Za-z0-9_-]``, up to 64
  characters, so ``target/tool`` goes as ``target__tool`` (shortened with a
  digest past 64) and comes back qualified.
- **Messages.** The system sections become one ``system`` message. A
  canonical user turn becomes its ``tool`` messages first, one per result in
  order (they must follow the assistant turn that called them), then a
  ``user`` message with its text, if it has any. An assistant turn's text
  is joined into ``content`` and its calls go as ``tool_calls`` with the
  arguments serialized.
- **Tool errors.** Chat Completions has no error flag on a tool message, so
  an error result's text is prefixed with ``[tool error]``.
- **Caching.** No cache markers: the protocol has none. OpenAI caches long
  prompts by itself, and the reply's cached-token counts are priced.
- **Thinking.** For a model whose catalog entry turns thinking off
  (``disabled``), the request sends ``reasoning_effort: "none"``. Reasoning
  text in a reply is not replayed (review queue, 3.2 item 3).
- **Arguments.** A tool call whose arguments are not a JSON object is an
  unreadable reply (``WireFormatError``), not a guessed empty call.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

import httpx2
from pydantic import ValidationError

from governor_core.model_bridge import (
    BridgeModelClient,
    Endpoint,
    ToolNames,
    WireFormatError,
    WireReply,
    WireRequest,
)
from governor_core.model_catalog import ModelCapabilities, ModelCatalog, Thinking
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
from governor_core.types.tools import TOOL_NAME_PATTERN, ToolCall
from governor_llm_openai.transport import Httpx2Post
from governor_llm_openai.wire import (
    ChatAssistantMessage,
    ChatCompletion,
    ChatError,
    ChatFunction,
    ChatFunctionCall,
    ChatMessage,
    ChatReplyMessage,
    ChatRequest,
    ChatSystemMessage,
    ChatTool,
    ChatToolCall,
    ChatToolMessage,
    ChatUsage,
    ChatUserMessage,
)

__all__ = ["MAX_TOOL_NAME", "TOOL_ERROR_PREFIX", "OpenAIChat", "OpenAIChatClient"]

MAX_TOOL_NAME = 64
TOOL_ERROR_PREFIX = "[tool error] "
_TOOL_NAME = re.compile(TOOL_NAME_PATTERN)
_EMPTY_TURN = "(no content)"
_SECTION_SEPARATOR = "\n\n"

_STOP_REASONS = {
    "stop": StopReason.END_TURN,
    "tool_calls": StopReason.TOOL_USE,
    "function_call": StopReason.TOOL_USE,
    "length": StopReason.MAX_TOKENS,
    "content_filter": StopReason.REFUSAL,
}


class OpenAIChat:
    """``POST /v1/chat/completions`` (``openai-chat``)."""

    name = "openai-chat"
    path = "/v1/chat/completions"
    headers: Mapping[str, str] = {"content-type": "application/json"}

    def encode(self, request: ModelRequest, capabilities: ModelCapabilities) -> WireRequest:
        names = ToolNames((tool.name for tool in request.tools), max_length=MAX_TOOL_NAME)
        messages: list[ChatMessage] = []
        if request.system:
            messages.append(
                ChatSystemMessage(
                    content=_SECTION_SEPARATOR.join(render_section(s) for s in request.system)
                )
            )
        for message in request.messages:
            messages.extend(_messages(message, names))
        tools = tuple(
            ChatTool(
                function=ChatFunction(
                    name=names.to_wire(tool.name),
                    description=tool.description,
                    parameters=tool.input_schema,
                )
            )
            for tool in request.tools
        )
        body = ChatRequest(
            model=request.model,
            messages=tuple(messages),
            max_completion_tokens=request.max_tokens,
            tools=tools or None,
            reasoning_effort="none" if capabilities.thinking is Thinking.DISABLED else None,
        )
        return WireRequest(body=body.model_dump(mode="json", exclude_none=True), names=names)

    def decode(self, content: bytes, sent: WireRequest) -> WireReply:
        try:
            reply = ChatCompletion.model_validate_json(content)
        except ValidationError as exc:
            raise WireFormatError(str(exc)) from exc
        choice = reply.choices[0]
        message = _assistant(choice.message, sent.names)
        stop = _STOP_REASONS.get(choice.finish_reason or "", StopReason.OTHER)
        if message.tool_calls and stop is StopReason.END_TURN:
            # Some compatible providers report "stop" on a turn that calls tools.
            stop = StopReason.TOOL_USE
        if choice.message.refusal and not message.tool_calls:
            stop = StopReason.REFUSAL
        return WireReply(
            message=message, stop_reason=stop, model=reply.model, usage=_usage(reply.usage)
        )

    def error_text(self, content: bytes) -> str:
        try:
            message = ChatError.model_validate_json(content).error.message
        except ValidationError:
            message = ""
        return message or content.decode("utf-8", "replace")[:500]


class OpenAIChatClient(BridgeModelClient):
    """The Bridge client over :class:`OpenAIChat` and ``httpx2``.

    ``base_url`` is the LLM listener's (for example ``https://agentgateway:4443``).
    """

    def __init__(
        self, base_url: str, http: httpx2.AsyncClient, *, catalog: ModelCatalog | None = None
    ) -> None:
        super().__init__(
            OpenAIChat(), Endpoint(base_url=base_url), Httpx2Post(http), catalog=catalog
        )


# ----- canonical to wire -------------------------------------------------------------


def _messages(message: Message, names: ToolNames) -> list[ChatMessage]:
    if message.role is Role.ASSISTANT:
        return [_assistant_message(message.content, names)]
    out: list[ChatMessage] = []
    texts: list[str] = []
    for block in message.content:
        if isinstance(block, ToolResultBlock):
            out.append(ChatToolMessage(tool_call_id=block.call_id, content=_result_text(block)))
        elif isinstance(block, Section) and block.text:
            texts.append(render_section(block))
    if texts or not out:
        out.append(ChatUserMessage(content=_SECTION_SEPARATOR.join(texts) or _EMPTY_TURN))
    return out


def _assistant_message(blocks: tuple[Block, ...], names: ToolNames) -> ChatAssistantMessage:
    texts = [render_section(b) for b in blocks if isinstance(b, Section) and b.text]
    calls = tuple(
        ChatToolCall(
            id=b.call.id,
            function=ChatFunctionCall(
                name=names.to_wire(b.call.name),
                arguments=json.dumps(b.call.arguments, sort_keys=True),
            ),
        )
        for b in blocks
        if isinstance(b, ToolUseBlock)
    )
    content = _SECTION_SEPARATOR.join(texts) or (None if calls else _EMPTY_TURN)
    return ChatAssistantMessage(content=content, tool_calls=calls or None)


def _result_text(block: ToolResultBlock) -> str:
    result = block.result
    text = result.text
    if not text and result.structured_content is not None:
        text = json.dumps(result.structured_content, sort_keys=True)
    return f"{TOOL_ERROR_PREFIX}{text}" if result.is_error else text


# ----- wire to canonical -------------------------------------------------------------


def _assistant(reply: ChatReplyMessage, names: ToolNames) -> Message:
    content: list[Block] = []
    if reply.content:
        content.append(Section(text=reply.content, source=Source.MODEL))
    elif reply.refusal:
        content.append(Section(text=reply.refusal, source=Source.MODEL))
    for call in reply.tool_calls or ():
        if call.type != "function" or not call.id or not call.function.name:
            raise WireFormatError(f"the model returned an unusable tool call {call.id!r}")
        name = names.from_wire(call.function.name)
        if not _TOOL_NAME.fullmatch(name):
            raise WireFormatError(f"the model called a tool with an unusable name {name!r}")
        content.append(
            ToolUseBlock(
                call=ToolCall(id=call.id, name=name, arguments=_arguments(call.function.arguments))
            )
        )
    if not content:
        content.append(Section(text="", source=Source.MODEL))
    return Message(role=Role.ASSISTANT, content=tuple(content))


def _arguments(raw: str) -> JsonObject:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WireFormatError(f"a tool call's arguments are not JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise WireFormatError("a tool call's arguments are not a JSON object")
    return parsed


def _usage(usage: ChatUsage) -> Usage:
    details = usage.prompt_tokens_details
    cached = (details.cached_tokens or 0) if details is not None else 0
    written = (details.cache_write_tokens or 0) if details is not None else 0
    # prompt_tokens counts every prompt token; the canonical buckets are disjoint.
    return Usage(
        input_tokens=max(usage.prompt_tokens - cached - written, 0),
        output_tokens=usage.completion_tokens,
        cache_write_tokens=written,
        cache_read_tokens=cached,
    )
