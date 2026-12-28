"""Translation between Pydantic AI's messages and the canonical ones."""

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import RequestUsage

from governor_core.model_catalog import default_model_catalog
from governor_core.ports.model import StopReason
from governor_core.types.cost import Usage
from governor_core.types.messages import (
    Message,
    Role,
    Section,
    Source,
    ToolResultBlock,
    ToolUseBlock,
)
from governor_core.types.tools import ToolCall, ToolResult
from governor_runtime_pydantic_ai.convert import history, model_response, result_text, usage_of
from governor_runtime_pydantic_ai.names import ToolNames

NAMES = ToolNames(["ds-tools/fit_model", "signal_transition"])


def test_usage_keeps_the_four_buckets_disjoint() -> None:
    usage = RequestUsage(input_tokens=810, output_tokens=46, cache_write_tokens=590)
    assert usage_of(usage) == Usage(input_tokens=220, output_tokens=46, cache_write_tokens=590)


def test_a_response_is_priced_from_the_catalog_with_qualified_names() -> None:
    entry = default_model_catalog().require("claude-haiku-5-5")
    response = ModelResponse(
        parts=[
            TextPart("Fitting."),
            ToolCallPart("ds-tools__fit_model", {"k": 1}, tool_call_id="c1"),
        ],
        usage=RequestUsage(input_tokens=1000, output_tokens=100),
        model_name="claude-haiku-5-5",
        finish_reason="tool_call",
    )
    canonical = model_response(response, NAMES, entry)
    assert canonical.stop_reason is StopReason.TOOL_USE
    assert canonical.message.tool_calls == (
        ToolCall(id="c1", name="ds-tools/fit_model", arguments={"k": 1}),
    )
    assert canonical.cost.usd == entry.cost_usd(Usage(input_tokens=1000, output_tokens=100))


def test_spec_messages_become_history_with_wire_names() -> None:
    call = ToolCall(id="c1", name="ds-tools/fit_model", arguments={})
    messages = (
        Message(role=Role.USER, content=(Section(text="Go.", source=Source.INSTRUCTION),)),
        Message(role=Role.ASSISTANT, content=(ToolUseBlock(call=call),)),
        Message(
            role=Role.USER,
            content=(
                ToolResultBlock(call_id="c1", result=ToolResult(text="boom", is_error=True)),
                Section(text="Try again.", source=Source.GATE),
            ),
        ),
    )
    first, second, third = history(messages, NAMES)
    assert isinstance(first, ModelRequest) and isinstance(first.parts[0], UserPromptPart)
    assert isinstance(second, ModelResponse)
    assert isinstance(second.parts[0], ToolCallPart)
    assert second.parts[0].tool_name == "ds-tools__fit_model"
    assert isinstance(third, ModelRequest)
    returned, prompt = third.parts
    assert isinstance(returned, ToolReturnPart)
    assert (returned.tool_name, returned.content, returned.outcome) == (
        "ds-tools__fit_model",
        "boom",
        "failed",
    )
    assert isinstance(prompt, UserPromptPart) and prompt.content == "Try again."


def test_a_result_without_text_shows_its_structured_content() -> None:
    assert result_text(ToolResult(structured_content={"b": 2, "a": 1})) == '{"a": 1, "b": 2}'
