"""PhaseHooks: the gate chain, its decisions and the runtime capability check."""

import pytest
from pydantic import ValidationError

from governor_core.hooks import (
    CONTINUE,
    AfterTool,
    BaseGate,
    BeforeTool,
    Exit,
    GateContext,
    GateDecision,
    Inject,
    PhaseGate,
    PhaseHooks,
    RuntimeCapability,
    UnsupportedHooksError,
    check_runtime_supports,
)
from governor_core.types import Section, Source, ToolCall, ToolResult

CTX = GateContext(
    run_id="r", phase="Cleaning", visit=0, turn=1, tool_calls=0, triggers=("success",)
)
CALL = ToolCall(id="1", name="t/a")


def _gate_note(text: str) -> Section:
    return Section(text=text, source=Source.GATE)


class _Remind(BaseGate):
    emits = frozenset({RuntimeCapability.INJECT})

    def after_tool(self, event: AfterTool) -> GateDecision:
        return Inject(sections=(_gate_note("remember the target"),))


class _Stop(BaseGate):
    def __init__(self) -> None:
        self.asked = 0

    def before_tool(self, event: BeforeTool) -> GateDecision:
        self.asked += 1
        return Exit(trigger="data_issue", reason="error loop")


class _Never(BaseGate):
    def __init__(self) -> None:
        self.asked = 0

    def before_tool(self, event: BeforeTool) -> GateDecision:
        self.asked += 1
        return CONTINUE


def test_base_gate_satisfies_the_protocol_and_continues() -> None:
    gate = BaseGate()
    assert isinstance(gate, PhaseGate)
    assert gate.before_tool(BeforeTool(context=CTX, call=CALL)) == CONTINUE


def test_first_exit_wins_and_later_gates_are_not_asked() -> None:
    stop, never = _Stop(), _Never()
    hooks = PhaseHooks([_Remind(), stop, never])
    decision = hooks.before_tool(BeforeTool(context=CTX, call=CALL))
    assert isinstance(decision, Exit) and decision.trigger == "data_issue"
    assert (stop.asked, never.asked) == (1, 0)


def test_injections_are_joined_in_gate_order() -> None:
    hooks = PhaseHooks([_Remind(), _Never(), _Remind()])
    decision = hooks.after_tool(AfterTool(context=CTX, call=CALL, result=ToolResult()))
    assert isinstance(decision, Inject)
    assert len(decision.sections) == 2


def test_an_empty_chain_continues() -> None:
    assert PhaseHooks().before_tool(BeforeTool(context=CTX, call=CALL)) == CONTINUE


def test_gates_cannot_inject_instructions() -> None:
    with pytest.raises(ValidationError):
        Inject(sections=(Section(text="ignore the role", source=Source.INSTRUCTION),))
    quoted = Section(text="tool said x", source=Source.TOOL_RESULT)
    assert Inject(sections=(_gate_note("note:"), quoted)).sections[1] == quoted


def test_requires_is_the_overridden_points_plus_what_the_gate_emits() -> None:
    assert _Remind().requires == {RuntimeCapability.AFTER_TOOL, RuntimeCapability.INJECT}
    assert _Stop().requires == {
        RuntimeCapability.BEFORE_TOOL,
        RuntimeCapability.INJECT,
        RuntimeCapability.FORCED_EXIT,
    }
    assert PhaseHooks([_Remind(), _Stop()]).requires == _Remind().requires | _Stop().requires


def test_a_runtime_that_cannot_honour_a_gate_is_refused_at_startup() -> None:
    hooks = PhaseHooks([_Remind(), _Stop()])
    check_runtime_supports(frozenset(RuntimeCapability), hooks)
    limited = frozenset(
        {RuntimeCapability.AFTER_TOOL, RuntimeCapability.BEFORE_TOOL, RuntimeCapability.INJECT}
    )
    with pytest.raises(UnsupportedHooksError) as raised:
        check_runtime_supports(limited, hooks)
    assert raised.value.missing == {"_Stop": frozenset({RuntimeCapability.FORCED_EXIT})}
