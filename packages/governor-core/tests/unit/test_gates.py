"""The core's generic gates (plan 1.5), ported from GOVERNOR's specialist counters."""

from governor_core.gates import (
    FINISH_TOOL,
    ConsecutiveErrorsGate,
    InvalidTriggerGate,
    RejectedFinishGate,
    SilenceGate,
    generic_gates,
)
from governor_core.hooks import (
    CONTINUE,
    AfterModel,
    AfterTool,
    BeforeModel,
    BeforeTool,
    Exit,
    GateContext,
    PhaseHooks,
    RuntimeCapability,
    check_runtime_supports,
)
from governor_core.ports.model import ModelResponse, StopReason
from governor_core.types import Section, Source, ToolCall, ToolResult
from governor_core.types.messages import Message, Role, ToolUseBlock

CTX = GateContext(
    run_id="r", phase="Work", visit=0, turn=1, tool_calls=0, triggers=("success", "data_issue")
)


def _response(*, tool: bool) -> AfterModel:
    block = (
        ToolUseBlock(call=ToolCall(id="1", name="t/a"))
        if tool
        else Section(text="thinking", source=Source.MODEL)
    )
    response = ModelResponse(
        message=Message(role=Role.ASSISTANT, content=(block,)),
        stop_reason=StopReason.TOOL_USE if tool else StopReason.END_TURN,
        model="m",
    )
    return AfterModel(context=CTX, response=response)


def _result(*, error: bool) -> AfterTool:
    return AfterTool(
        context=CTX, call=ToolCall(id="1", name="t/a"), result=ToolResult(is_error=error)
    )


def _finish(trigger: str | int | None) -> BeforeTool:
    return BeforeTool(
        context=CTX, call=ToolCall(id="f", name=FINISH_TOOL, arguments={"trigger": trigger})
    )


def test_silence_exits_on_the_third_silent_turn() -> None:
    gate = SilenceGate("data_issue")
    assert gate.after_model(_response(tool=False)) == CONTINUE
    assert gate.after_model(_response(tool=False)) == CONTINUE
    decision = gate.after_model(_response(tool=False))
    assert isinstance(decision, Exit) and decision.trigger == "data_issue"


def test_a_tool_call_resets_the_silence_count() -> None:
    gate = SilenceGate("data_issue")
    for _ in range(2):
        gate.after_model(_response(tool=False))
    gate.after_model(_response(tool=True))
    assert gate.after_model(_response(tool=False)) == CONTINUE


def test_errors_exit_on_the_fifth_in_a_row_and_a_success_resets() -> None:
    gate = ConsecutiveErrorsGate("data_issue")
    for _ in range(4):
        assert gate.after_tool(_result(error=True)) == CONTINUE
    assert gate.after_tool(_result(error=False)) == CONTINUE
    for _ in range(4):
        assert gate.after_tool(_result(error=True)) == CONTINUE
    decision = gate.after_tool(_result(error=True))
    assert isinstance(decision, Exit) and decision.trigger == "data_issue"


def test_invalid_triggers_exit_with_the_invalid_trigger_on_the_third() -> None:
    gate = InvalidTriggerGate("data_issue")
    assert gate.before_tool(_finish("bogus")) == CONTINUE
    assert gate.before_tool(_finish("bogus")) == CONTINUE
    decision = gate.before_tool(_finish("bogus"))
    assert isinstance(decision, Exit) and decision.trigger == "bogus"


def test_a_valid_finish_resets_and_other_tools_are_ignored() -> None:
    gate = InvalidTriggerGate("data_issue")
    gate.before_tool(_finish("bogus"))
    gate.before_tool(_finish("bogus"))
    assert gate.before_tool(_finish("success")) == CONTINUE
    other = BeforeTool(context=CTX, call=ToolCall(id="x", name="t/a"))
    assert gate.before_tool(other) == CONTINUE
    assert gate.before_tool(_finish("bogus")) == CONTINUE


def test_a_malformed_trigger_exits_with_the_fallback() -> None:
    for bad in ("Not Valid", 7, None):
        decision = InvalidTriggerGate("data_issue", limit=1).before_tool(_finish(bad))
        assert isinstance(decision, Exit) and decision.trigger == "data_issue"


def test_the_generic_gates_need_only_their_points_and_forced_exit() -> None:
    hooks = PhaseHooks(generic_gates("data_issue"))
    assert hooks.requires == frozenset(
        {
            RuntimeCapability.BEFORE_MODEL,
            RuntimeCapability.AFTER_MODEL,
            RuntimeCapability.AFTER_TOOL,
            RuntimeCapability.BEFORE_TOOL,
            RuntimeCapability.FORCED_EXIT,
        }
    )
    check_runtime_supports(hooks.requires, hooks)


def test_generic_gates_are_fresh_per_visit() -> None:
    first, second = generic_gates("data_issue"), generic_gates("data_issue")
    assert all(a is not b for a, b in zip(first, second, strict=True))


def _before_model(rejected: int) -> BeforeModel:
    return BeforeModel(context=CTX.model_copy(update={"finish_rejections": rejected}), messages=())


def test_rejected_finishes_exit_before_the_model_once_the_limit_is_reached() -> None:
    gate = RejectedFinishGate("data_issue")
    assert gate.before_model(_before_model(0)) == CONTINUE
    assert gate.before_model(_before_model(2)) == CONTINUE
    decision = gate.before_model(_before_model(3))
    assert isinstance(decision, Exit) and decision.trigger == "data_issue"
    assert "3 finish calls in a row" in decision.reason


def test_the_rejected_finish_gate_takes_the_domains_trigger() -> None:
    gates = generic_gates("success", rejected_finish_trigger="data_issue")
    (gate,) = [g for g in gates if isinstance(g, RejectedFinishGate)]
    decision = gate.before_model(_before_model(3))
    assert isinstance(decision, Exit) and decision.trigger == "data_issue"
    (default,) = [g for g in generic_gates("success") if isinstance(g, RejectedFinishGate)]
    decision = default.before_model(_before_model(3))
    assert isinstance(decision, Exit) and decision.trigger == "success"


def test_the_rejected_finish_gate_runs_after_the_invalid_trigger_gate() -> None:
    names = [g.name for g in generic_gates("data_issue")]
    assert names.index("RejectedFinishGate") > names.index("InvalidTriggerGate")
