"""A Pydantic AI model that answers through a core :class:`~governor_core.ports.model.ModelClient`.

:func:`client_models` is a :data:`~governor_runtime_pydantic_ai.model.ModelFactory`
whose model sends each Pydantic AI request to a ``ModelClient`` in the
canonical format and turns the answer back into Pydantic AI's. It lets the
Pydantic AI runtime run on any model adapter of the ``ModelClient`` port, and
in particular on the testkit's scripted model, so the runtime contract suite
and the parity suite (plan 7.3) drive both runtimes from the same scripts.

What the client sees is the request as the model would see it:

- ``system``: the run's instructions, joined as Pydantic AI sends them;
- ``messages``: user turns (prompts, tool results, and Pydantic AI's own
  retry prompts as failed tool results or text) and assistant turns (text
  and tool calls), in order; thinking parts are dropped;
- ``tools``: the visit's tools under their qualified names, then the finish
  tool. A qualified name comes from the tool definition's metadata
  (:data:`QUALIFIED_NAME`, which the runtime's toolset sets), so a tool call
  in the answer maps back to the wire name the toolset knows.

A tool result carries what the model sees: its text and whether it failed.
Structured content never reaches a model on this runtime (record 0003), so
it is not in the request either.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager

from pydantic_ai.messages import (
    FinishReason,
    ModelMessage,
    ModelRequestPart,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.messages import ModelRequest as PaiRequest
from pydantic_ai.messages import ModelResponse as PaiResponse
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage

from governor_core.model_catalog import ModelEntry
from governor_core.ports.model import ModelClient, ModelRequest, ModelResponse, StopReason
from governor_core.ports.runtime import PhaseSpec
from governor_core.types.messages import (
    Block,
    Message,
    Role,
    Section,
    Source,
    ToolResultBlock,
    ToolUseBlock,
)
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec
from governor_runtime_pydantic_ai.model import ModelFactory
from governor_runtime_pydantic_ai.names import QUALIFIED_NAME

__all__ = ["client_models"]

_FINISH_REASONS: dict[StopReason, FinishReason] = {
    StopReason.END_TURN: "stop",
    StopReason.TOOL_USE: "tool_call",
    StopReason.MAX_TOKENS: "length",
    StopReason.REFUSAL: "content_filter",
}


def client_models(client: ModelClient, *, max_tokens: int = 4096) -> ModelFactory:
    """A model factory whose every visit's model answers through ``client``."""

    @asynccontextmanager
    async def open_model(spec: PhaseSpec, entry: ModelEntry) -> AsyncIterator[Model]:
        async def answer(messages: list[ModelMessage], info: AgentInfo) -> PaiResponse:
            tools = _Tools(info.function_tools, info.output_tools)
            request = ModelRequest(
                model=entry.id,
                system=_system(info.instructions),
                messages=tuple(_messages(messages, tools)),
                tools=tools.specs,
                max_tokens=max_tokens,
            )
            return _response(await client.complete(request), tools)

        yield FunctionModel(answer, model_name=entry.id)

    return open_model


class _Tools:
    """The request's tools: qualified names for the client, wire names for Pydantic AI."""

    def __init__(
        self, function_tools: Sequence[ToolDefinition], output_tools: Sequence[ToolDefinition]
    ) -> None:
        self._to_wire: dict[str, str] = {}
        self._from_wire: dict[str, str] = {}
        specs: list[ToolSpec] = []
        for tool in (*function_tools, *output_tools):
            qualified = _qualified(tool)
            self._to_wire[qualified] = tool.name
            self._from_wire[tool.name] = qualified
            specs.append(
                ToolSpec(
                    name=qualified,
                    description=tool.description or "",
                    input_schema=tool.parameters_json_schema,
                )
            )
        self.specs = tuple(specs)

    def to_wire(self, name: str) -> str:
        """The wire name for ``name``. A tool the request did not offer keeps the name the
        client gave, so the runtime handles the call the client asked for (as the
        reference runtime does with the same client)."""
        return self._to_wire.get(name, name)

    def from_wire(self, wire: str) -> str:
        return self._from_wire.get(wire, wire)


def _qualified(tool: ToolDefinition) -> str:
    name = (tool.metadata or {}).get(QUALIFIED_NAME)
    return name if isinstance(name, str) and name else tool.name


def _system(instructions: str | None) -> tuple[Section, ...]:
    if not instructions:
        return ()
    return (Section(text=instructions, source=Source.INSTRUCTION),)


def _messages(messages: Iterable[ModelMessage], tools: _Tools) -> Iterable[Message]:
    for message in messages:
        if isinstance(message, PaiResponse):
            blocks: list[Block] = []
            for part in message.parts:
                if isinstance(part, TextPart) and part.content:
                    blocks.append(Section(text=part.content, source=Source.MODEL))
                elif isinstance(part, ToolCallPart):
                    call = ToolCall(
                        id=part.tool_call_id,
                        name=tools.from_wire(part.tool_name),
                        arguments=part.args_as_dict(),
                    )
                    blocks.append(ToolUseBlock(call=call))
            if blocks:
                yield Message(role=Role.ASSISTANT, content=tuple(blocks))
        elif isinstance(message, PaiRequest):
            content = tuple(b for part in message.parts for b in _request_blocks(part))
            if content:
                yield Message(role=Role.USER, content=content)


def _request_blocks(part: ModelRequestPart) -> Iterable[Block]:
    if isinstance(part, UserPromptPart):
        text = part.content if isinstance(part.content, str) else _text_of(part.content)
        if text:
            yield Section(text=text, source=Source.INSTRUCTION)
    elif isinstance(part, ToolReturnPart):
        yield ToolResultBlock(
            call_id=part.tool_call_id,
            # Unwrapped: the Anthropic wire marks a failed result with is_error.
            result=ToolResult(
                text=part.model_response_str(wrap_if_error=False),
                is_error=part.outcome != "success",
            ),
        )
    elif isinstance(part, RetryPromptPart):
        text = part.model_response()
        if part.tool_name is not None:
            yield ToolResultBlock(
                call_id=part.tool_call_id, result=ToolResult(text=text, is_error=True)
            )
        else:
            yield Section(text=text, source=Source.INSTRUCTION)
    # System prompt parts are in ``instructions``; other parts carry nothing a model reads.


def _text_of(content: Iterable[object]) -> str:
    return "\n".join(item for item in content if isinstance(item, str))


def _response(response: ModelResponse, tools: _Tools) -> PaiResponse:
    parts: list[TextPart | ToolCallPart] = []
    for block in response.message.content:
        if isinstance(block, Section) and block.text:
            parts.append(TextPart(block.text))
        elif isinstance(block, ToolUseBlock):
            parts.append(
                ToolCallPart(
                    tools.to_wire(block.call.name),
                    dict(block.call.arguments),
                    tool_call_id=block.call.id,
                )
            )
    usage = response.usage
    return PaiResponse(
        parts=parts or [TextPart("")],
        usage=RequestUsage(
            # Pydantic AI counts cache reads and writes in its input tokens (record 0003).
            input_tokens=usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
        ),
        model_name=response.model,
        finish_reason=_FINISH_REASONS.get(response.stop_reason),
    )
