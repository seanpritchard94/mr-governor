import asyncio

import pytest

from governor_core.ports.model import ModelError, ModelRequest, ModelResponse, StopReason
from governor_core.types.cost import Usage
from governor_core.types.messages import Message, Role, Section, Source
from governor_core.types.tools import ToolSpec
from governor_testkit.scripted_llm import (
    FINISH_TOOL,
    ScriptedModelClient,
    ScriptError,
    Turn,
    call,
    finish,
    say,
)


def request(*tools: str) -> ModelRequest:
    return ModelRequest(
        model="claude-test",
        messages=(
            Message(role=Role.USER, content=(Section(text="go", source=Source.INSTRUCTION),)),
        ),
        tools=tuple(ToolSpec(name=t) for t in tools),
        max_tokens=100,
    )


def complete(client: ScriptedModelClient, req: ModelRequest) -> ModelResponse:
    return asyncio.run(client.complete(req))


def test_turns_render_in_the_canonical_format() -> None:
    client = ScriptedModelClient(
        [
            call("ds-tools/get_stats", {"dataset": "train"}, text="Looking first."),
            finish("success", arguments={"reasoning": "done"}),
        ]
    )
    first = complete(client, request("ds-tools/get_stats", FINISH_TOOL))
    assert first.stop_reason is StopReason.TOOL_USE
    assert first.model == "claude-test"
    text, use = first.message.content
    assert isinstance(text, Section) and text.source is Source.MODEL
    assert [c.name for c in first.message.tool_calls] == ["ds-tools/get_stats"]

    second = complete(client, request("ds-tools/get_stats", FINISH_TOOL))
    (done,) = second.message.tool_calls
    assert done.name == FINISH_TOOL
    assert done.arguments == {"reasoning": "done", "trigger": "success"}
    assert done.id != first.message.tool_calls[0].id
    client.assert_exhausted()
    assert len(client.requests) == 2


def test_a_text_turn_ends_the_turn_and_carries_usage() -> None:
    client = ScriptedModelClient([say("hi", usage=Usage(input_tokens=3, output_tokens=1))])
    response = complete(client, request())
    assert response.stop_reason is StopReason.END_TURN
    assert response.usage.output_tokens == 1


def test_a_call_to_a_tool_not_offered_is_a_script_error() -> None:
    client = ScriptedModelClient([call("ds-tools/resample")])
    with pytest.raises(ScriptError, match="resample"):
        complete(client, request("ds-tools/get_stats"))


def test_strict_tools_can_be_turned_off() -> None:
    client = ScriptedModelClient([call("ds-tools/resample")], strict_tools=False)
    assert complete(client, request()).message.tool_calls[0].name == "ds-tools/resample"


def test_steps_can_be_responses_or_functions_of_the_request() -> None:
    def echo_model(req: ModelRequest) -> Turn:
        return say(f"tools: {len(req.tools)}")

    ready = ModelResponse(
        message=Message(role=Role.ASSISTANT, content=(Section(text="ready", source=Source.MODEL),)),
        stop_reason=StopReason.END_TURN,
        model="m",
    )
    client = ScriptedModelClient([echo_model, ready])
    assert complete(client, request("a/b")).message.content[0] == Section(
        text="tools: 1", source=Source.MODEL
    )
    assert complete(client, request()) is ready


def test_running_out_is_a_model_error_and_unused_steps_are_reported() -> None:
    with pytest.raises(ModelError):
        complete(ScriptedModelClient([]), request())
    with pytest.raises(ScriptError, match="1 scripted step"):
        ScriptedModelClient([say("unused")]).assert_exhausted()


def test_an_empty_turn_is_refused() -> None:
    with pytest.raises(ScriptError):
        Turn()
