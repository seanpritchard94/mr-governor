"""Translation between Pydantic AI's messages and mr-governor's canonical ones.

Nothing from Pydantic AI leaves this adapter (architecture principle 4):
gates see :class:`~governor_core.ports.model.ModelResponse` and
:class:`~governor_core.types.messages.Message`, priced from the model
catalog, the only price list.

**Usage.** Pydantic AI's ``input_tokens`` includes cache reads and writes
(decision record 0003, "Usage conventions"); the canonical
:class:`~governor_core.types.cost.Usage` keeps the four buckets disjoint, so
:func:`usage_of` subtracts them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequestPart,
    ModelResponsePart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.messages import ModelRequest as PaiRequest
from pydantic_ai.messages import ModelResponse as PaiResponse
from pydantic_ai.usage import RequestUsage

from governor_core.model_catalog import ModelEntry
from governor_core.ports.model import ModelResponse, StopReason
from governor_core.types.cost import Cost, Usage
from governor_core.types.messages import (
    Block,
    Message,
    Role,
    Section,
    Source,
    ToolResultBlock,
    ToolUseBlock,
    render_section,
    render_sections,
)
from governor_core.types.tools import TOOL_NAME_PATTERN, ToolCall, ToolResult
from governor_runtime_pydantic_ai.model import PydanticAIModelError
from governor_runtime_pydantic_ai.names import ToolNames

__all__ = [
    "MAX_TOOL_RESULT_CHARS",
    "UnusableToolCallError",
    "history",
    "instructions",
    "model_response",
    "result_text",
    "usage_of",
]

MAX_TOOL_RESULT_CHARS = 30_000
"""GOVERNOR's ``_MAX_TOOL_RESULT_CHARS``, as the reference runtime cuts results
for the model (the full text still reaches the gates and the event)."""

_TOOL_NAME = re.compile(TOOL_NAME_PATTERN)

_STOP_REASONS = {
    "stop": StopReason.END_TURN,
    "tool_call": StopReason.TOOL_USE,
    "length": StopReason.MAX_TOKENS,
    "content_filter": StopReason.REFUSAL,
}


class UnusableToolCallError(PydanticAIModelError):
    """The model called a tool under a name no tool can have: the visit fails, as
    with the reference runtime's model adapter."""


def usage_of(usage: RequestUsage) -> Usage:
    """Pydantic AI's usage for one request, with the four buckets disjoint."""
    cached = usage.cache_read_tokens + usage.cache_write_tokens
    return Usage(
        input_tokens=max(usage.input_tokens - cached, 0),
        output_tokens=usage.output_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        cache_read_tokens=usage.cache_read_tokens,
    )


def model_response(response: PaiResponse, names: ToolNames, entry: ModelEntry) -> ModelResponse:
    """One Pydantic AI response as the canonical response, priced from ``entry``."""
    content: list[Block] = []
    for part in response.parts:
        if isinstance(part, TextPart) and part.content:
            content.append(Section(text=part.content, source=Source.MODEL))
        elif isinstance(part, ToolCallPart):
            content.append(ToolUseBlock(call=_tool_call(part, names)))
        # Thinking and other parts are not shown to gates, as the reference
        # runtime's model adapter drops them (review queue, 3.2 item 3).
    if not content:
        content.append(Section(text="", source=Source.MODEL))
    usage = usage_of(response.usage)
    reason = response.finish_reason
    return ModelResponse(
        message=Message(role=Role.ASSISTANT, content=tuple(content)),
        stop_reason=_STOP_REASONS.get(reason, StopReason.OTHER) if reason else StopReason.OTHER,
        model=response.model_name or entry.id,
        usage=usage,
        cost=Cost(usd=entry.cost_usd(usage), usage=usage),
    )


def _tool_call(part: ToolCallPart, names: ToolNames) -> ToolCall:
    name = names.from_wire(part.tool_name)
    if not _TOOL_NAME.fullmatch(name):
        raise UnusableToolCallError(f"the model called a tool with an unusable name {name!r}")
    return ToolCall(id=part.tool_call_id, name=name, arguments=part.args_as_dict())


def result_text(result: ToolResult, *, max_chars: int = MAX_TOOL_RESULT_CHARS) -> str:
    """What the model sees of a tool result: its text, or its structured content as
    JSON when it has no text (as the reference runtime's model adapter sends it),
    cut to ``max_chars``. Pydantic AI's own MCP toolset would show structured
    content instead of text (record 0003); this keeps both runtimes alike."""
    text = result.text
    if not text and result.structured_content is not None:
        text = json.dumps(result.structured_content, sort_keys=True)
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n\n[... truncated, {len(text):,} chars total]"


def history(messages: Sequence[Message], names: ToolNames) -> list[ModelMessage]:
    """``PhaseSpec.messages`` as Pydantic AI's message history, in order."""
    converted: list[ModelMessage] = []
    called: dict[str, str] = {}
    """Each call id's wire name, so a later tool result names its tool."""
    for message in messages:
        if message.role is Role.ASSISTANT:
            parts = list(_response_parts(message.content, names))
            called.update(
                (p.tool_call_id, p.tool_name) for p in parts if isinstance(p, ToolCallPart)
            )
            converted.append(PaiResponse(parts=parts))
        else:
            converted.append(PaiRequest(parts=list(_request_parts(message.content, called))))
    return converted


def _response_parts(blocks: Iterable[Block], names: ToolNames) -> Iterable[ModelResponsePart]:
    for block in blocks:
        if isinstance(block, ToolUseBlock):
            yield ToolCallPart(
                names.to_wire(block.call.name),
                dict(block.call.arguments),
                tool_call_id=block.call.id,
            )
        elif isinstance(block, Section) and block.text:
            yield TextPart(block.text)


def _request_parts(blocks: Iterable[Block], called: dict[str, str]) -> Iterable[ModelRequestPart]:
    sections: list[Section] = []
    for block in blocks:
        if isinstance(block, Section):
            sections.append(block)
            continue
        if sections:
            yield UserPromptPart(render_sections(sections))
            sections = []
        if isinstance(block, ToolResultBlock):
            yield ToolReturnPart(
                tool_name=called.get(block.call_id, ""),
                content=result_text(block.result),
                tool_call_id=block.call_id,
                outcome="failed" if block.result.is_error else "success",
            )
    if sections:
        yield UserPromptPart(render_sections(sections))


def instructions(system: Sequence[Section]) -> list[str]:
    """The system sections as Pydantic AI instructions: each rendered, in order, unchanged."""
    return [render_section(section) for section in system]
