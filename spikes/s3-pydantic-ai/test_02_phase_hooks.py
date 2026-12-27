"""S3 rows: every PhaseHooks point (before_model, after_model, before_tool, after_tool),
each returning Continue, Inject or Exit; tool-call interception; message injection; forced exit."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import SkipModelRequest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext

from adapter import RunState, run_phase
from conftest import call, finish, make_spec, scripted
from fake_gateway import STATE
from port import BaseGate, Continue, Exit, GateDecision, Inject, ModelTurn, ToolCall, ToolOutcome

pytestmark = pytest.mark.anyio


def request_texts(model: Any, step: int) -> list[str]:
    """The user-visible text parts of the last request the model saw at `step`."""
    messages = model.seen[step][0]
    last = messages[-1]
    assert isinstance(last, ModelRequest)
    out: list[str] = []
    for part in last.parts:
        if isinstance(part, UserPromptPart):
            out.append(str(part.content))
        elif hasattr(part, "content") and isinstance(part.content, str):
            out.append(part.content)
    return out


def parts_of_last_request(model: Any, step: int) -> list[Any]:
    return list(model.seen[step][0][-1].parts)


# --- after_tool -------------------------------------------------------------------------------


class RefusalGate(BaseGate):
    """Reads structured content, as DS gates must (never message text)."""

    def __init__(self) -> None:
        self.seen: list[ToolOutcome] = []

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> GateDecision:
        self.seen.append(outcome)
        if (outcome.structured or {}).get("refusal") == "reject_stack_if_resampled":
            return Inject("Scorecard: stacking was refused after a resample. Blend instead.")
        return Continue()


async def test_after_tool_inject_lands_after_the_tool_return(gateway: Any) -> None:
    gate = RefusalGate()
    model = scripted([call("stack_models")], [finish()])
    outcome = await run_phase(make_spec(gateway), [gate], model=model)
    assert outcome.exit_reason == "signal"
    assert gate.seen[0].structured == {"refusal": "reject_stack_if_resampled"}
    parts = parts_of_last_request(model, 1)
    assert isinstance(parts[0], ToolReturnPart)
    assert "Blend instead" in str(parts[1].content), "the injected text follows the tool return in one request"
    assert [e.refusal for e in outcome.tool_events] == ["reject_stack_if_resampled"]


class ColumnCapGate(BaseGate):
    """Like GOVERNOR's FE column cap: exit when a shape crosses a limit."""

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> GateDecision:
        shape = (outcome.structured or {}).get("shape")
        if shape and shape[1] < 9:
            return Exit("data_issue", {"forbidden_tools": ["drop_columns"]}, "column cap")
        return Continue()


async def test_after_tool_exit_ends_the_visit(gateway: Any) -> None:
    model = scripted([call("drop_columns", columns=["a", "b"])], [finish()])
    outcome = await run_phase(make_spec(gateway), [ColumnCapGate()], model=model)
    assert outcome.exit_reason == "gate"
    assert outcome.trigger == "data_issue"
    assert outcome.directive == {"forbidden_tools": ["drop_columns"]}
    assert len(model.seen) == 1, "no further model call after the exit"
    assert len(outcome.calls) == 1, "per-call usage survives a forced exit"


# --- before_tool ------------------------------------------------------------------------------


class BlockGate(BaseGate):
    def __init__(self, decision: GateDecision) -> None:
        self.decision = decision

    async def before_tool(self, call: ToolCall) -> GateDecision:
        return self.decision if call.name == "get_stats" else Continue()


async def test_before_tool_inject_runs_the_call_then_adds_the_message(gateway: Any) -> None:
    """governor_core.hooks: an Inject from before_tool does not skip the call."""
    model = scripted([call("get_stats", dataset="train")], [finish()])
    await run_phase(make_spec(gateway), [BlockGate(Inject("Next, call fit_realmlp."))], model=model)
    assert "get_stats" in [n for n, _ in STATE.tool_calls], "the tool ran"
    parts = parts_of_last_request(model, 1)
    assert isinstance(parts[0], ToolReturnPart) and parts[0].tool_name == "get_stats"
    assert [p.content for p in parts[1:] if isinstance(p, UserPromptPart)] == ["Next, call fit_realmlp."]


class ConsecutiveErrorsGate(BaseGate):
    """Like GOVERNOR's consecutive-errors gate: exit after two failing calls in a row."""

    def __init__(self) -> None:
        self.errors = 0

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> GateDecision:
        self.errors = self.errors + 1 if outcome.is_error else 0
        return Exit("data_issue", reasoning="two tool errors") if self.errors >= 2 else Continue()


async def test_after_tool_sees_tool_errors(gateway: Any) -> None:
    """An isError result reaches Pydantic AI as a retry, which skips after_tool_execute; the
    adapter runs after_tool for it from the call wrapper."""
    model = scripted([call("impute_nulls", column="x")], [call("impute_nulls", column="y")], [finish()])
    outcome = await run_phase(make_spec(gateway), [ConsecutiveErrorsGate()], model=model)
    assert outcome.exit_reason == "gate" and outcome.trigger == "data_issue"
    assert [(e.name, e.is_error) for e in outcome.tool_events] == [("impute_nulls", True), ("impute_nulls", True)]


async def test_after_tool_sees_a_failed_job(gateway: Any) -> None:
    """A job that fails ends in a retry from the polling wrapper; after_tool still sees it."""
    model = scripted([call("fit_realmlp", n_cv=0)], [call("fit_realmlp", n_cv=0)], [finish()])
    outcome = await run_phase(make_spec(gateway), [ConsecutiveErrorsGate()], model=model)
    assert outcome.exit_reason == "gate" and outcome.trigger == "data_issue"
    assert [(e.name, e.is_error) for e in outcome.tool_events] == [("fit_realmlp", True), ("fit_realmlp", True)]


class CountingGate(BaseGate):
    def __init__(self) -> None:
        self.asked = 0

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> GateDecision:
        self.asked += 1
        return Continue()


async def test_gates_after_an_exit_are_not_asked(gateway: Any) -> None:
    """As in governor_core.hooks, the first Exit ends the chain."""
    counter = CountingGate()
    model = scripted([call("drop_columns", columns=["a", "b"])], [finish()])
    outcome = await run_phase(make_spec(gateway), [ColumnCapGate(), counter], model=model)
    assert outcome.exit_reason == "gate"
    assert counter.asked == 0


class InjectBeforeGate(BaseGate):
    async def before_tool(self, call: ToolCall) -> GateDecision:
        return Inject("Held note.") if call.name == "train_final_model" else Continue()


async def test_before_tool_inject_survives_a_denied_call(gateway: Any) -> None:
    """A call the gateway denies ends in a retry, not after_tool: the held message still goes out."""
    model = scripted([call("train_final_model")], [finish()])
    await run_phase(make_spec(gateway), [InjectBeforeGate()], model=model)
    texts = [str(p.content) for p in parts_of_last_request(model, 1) if isinstance(p, UserPromptPart)]
    assert texts == ["Held note."]


class StopBeforeModelGate(BaseGate):
    async def before_model(self, turn: ModelTurn) -> GateDecision:
        return Exit("below_threshold", reasoning="stop before the second call") if turn.turn >= 2 else Continue()


async def test_before_model_exit_makes_no_model_call(gateway: Any) -> None:
    """governor_core.hooks: from before_model, the call is not made."""
    model = scripted([call("get_stats", dataset="train")], [finish()])
    outcome = await run_phase(make_spec(gateway), [StopBeforeModelGate()], model=model)
    assert outcome.exit_reason == "gate" and outcome.trigger == "below_threshold"
    assert len(model.seen) == 1, "the second model call was never made"  # type: ignore[attr-defined]


async def test_before_tool_exit_skips_the_call(gateway: Any) -> None:
    model = scripted([call("get_stats", dataset="train")], [finish()])
    outcome = await run_phase(make_spec(gateway), [BlockGate(Exit("below_threshold"))], model=model)
    assert outcome.exit_reason == "gate" and outcome.trigger == "below_threshold"
    assert "get_stats" not in [n for n, _ in STATE.tool_calls]


class InvalidTriggerGate(BaseGate):
    """GOVERNOR's invalid-trigger gate, against the frozen hooks: the runtime rejects a trigger
    outside the schema's enum, and the gate only counts and exits on the third. The finish tool
    is an output tool in Pydantic AI, so the adapter runs before_tool for it from
    before_output_validate."""

    def __init__(self) -> None:
        self.rejected = 0

    async def before_tool(self, call: ToolCall) -> GateDecision:
        if call.name == "signal_transition" and call.args["trigger"] not in {"success", "below_threshold"}:
            self.rejected += 1
            if self.rejected >= 3:
                return Exit(call.args["trigger"], reasoning="three invalid triggers")
            return Continue()
        return Continue()


async def test_finish_tool_goes_through_before_tool(gateway: Any) -> None:
    gate = InvalidTriggerGate()
    model = scripted([finish("data_issue")], [finish("success")])
    outcome = await run_phase(make_spec(gateway), [gate], model=model)
    assert outcome.exit_reason == "signal" and outcome.trigger == "success"
    assert gate.rejected == 1
    retry = parts_of_last_request(model, 1)
    assert "not valid here" in str(retry[0].content)


async def test_finish_tool_gate_can_exit(gateway: Any) -> None:
    gate = InvalidTriggerGate()
    model = scripted([finish("data_issue")], [finish("data_issue")], [finish("data_issue")])
    outcome = await run_phase(make_spec(gateway), [gate], model=model)
    assert outcome.exit_reason == "gate" and outcome.trigger == "data_issue"


# --- before_model / after_model ----------------------------------------------------------------


class ReflectionGate(BaseGate):
    """Inject a reflection prompt before every third model call, as GOVERNOR's scorecard does."""

    async def before_model(self, turn: ModelTurn) -> GateDecision:
        if turn.turn == 2:
            return Inject("Reflection: summarize what you learned so far before the next tool call.")
        return Continue()


async def test_before_model_inject_goes_into_the_request_being_prepared(gateway: Any) -> None:
    model = scripted([call("get_stats", dataset="train")], [finish()])
    await run_phase(make_spec(gateway), [ReflectionGate()], model=model)
    texts = request_texts(model, 1)
    assert any("Reflection: summarize" in t for t in texts)


class SilenceGate(BaseGate):
    """GOVERNOR's silence gate: after N text-only responses, force below_threshold."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.silent = 0

    async def after_model(self, turn: ModelTurn) -> GateDecision:
        if turn.tool_calls:
            self.silent = 0
            return Continue()
        self.silent += 1
        if self.silent >= self.limit:
            return Exit("below_threshold", reasoning=f"{self.silent} silent responses")
        return Inject("Please call a tool or signal_transition to proceed.")


async def test_after_model_inject_and_exit(gateway: Any) -> None:
    model = scripted([TextPart("thinking...")], [TextPart("still thinking")], [TextPart("hmm")])
    outcome = await run_phase(make_spec(gateway), [SilenceGate(limit=3)], model=model)
    assert outcome.exit_reason == "gate" and outcome.trigger == "below_threshold"
    assert len(model.seen) == 3
    # Pydantic AI adds its own retry prompt for a text-only answer, as well as our re-prompt.
    second = " ".join(str(getattr(p, "content", "")) for p in parts_of_last_request(model, 1))
    assert "Please call a tool or signal_transition" in second


# --- Exit alternatives -------------------------------------------------------------------------


class SynthesizedExit(AbstractCapability[RunState]):
    """The other way to force an exit: answer the model call ourselves with a finish-tool call,
    as GOVERNOR appends a synthetic signal_transition. The run then ends normally."""

    async def before_model_request(
        self, ctx: RunContext[RunState], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if ctx.run_step >= 2:
            raise SkipModelRequest(
                ModelResponse(
                    parts=[ToolCallPart("signal_transition", {"trigger": "below_threshold", "reasoning": "forced"})]
                )
            )
        return request_context


async def test_exit_by_synthesized_finish_call(gateway: Any) -> None:
    from pydantic_ai import StructuredDict, ToolOutput

    from adapter import build_http_client, build_toolset
    from conftest import FINISH_SCHEMA

    spec = make_spec(gateway)
    client = build_http_client(spec)
    model = scripted([call("get_stats", dataset="train")], [finish()])
    agent = Agent(
        model,
        deps_type=RunState,
        output_type=ToolOutput(StructuredDict(FINISH_SCHEMA, name="signal_transition"), name="signal_transition"),
        toolsets=[build_toolset(spec, client)],
        capabilities=[SynthesizedExit()],
    )
    result = await agent.run(spec.user_prompt, deps=RunState(spec=spec))
    await client.aclose()
    assert result.output["trigger"] == "below_threshold"
    assert len(model.seen) == 1, "the second model call never happened"
    assert result.usage.requests == 2, "the synthesized response counts as a step"
