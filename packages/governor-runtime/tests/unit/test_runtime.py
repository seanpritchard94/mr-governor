"""The reference runtime's loop, driven by the scripted LLM through the fake gateway.

Ports the behaviour GOVERNOR's specialist tests pinned for the generic loop
(``test_invalid_trigger_rejection.py``, ``test_specialist_silence_gate.py``,
the failure-loop and max-tool-call paths, ``test_transition_directive.py``'s
enforcement), with the testkit's fakes in place of ``_ScriptedLLM`` and
``_StubMCP``.
"""

import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime, timedelta
from typing import ClassVar

import pytest

from governor_core.budget import BudgetDimension
from governor_core.decorators import PortTimeoutError, Timeout, decorate
from governor_core.events import EventBus, ToolCalled
from governor_core.hooks import (
    CONTINUE,
    AfterTool,
    BaseGate,
    GateDecision,
    Inject,
    PhaseHooks,
    RuntimeCapability,
)
from governor_core.lifecycle.schema import Budgets
from governor_core.policy.names import QualifiedTool
from governor_core.ports.model import ModelRequest, ModelResponse
from governor_core.ports.runtime import PhaseOutcome, PhaseSpec
from governor_core.ports.tools import ToolSession
from governor_core.types.cost import Cost
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject
from governor_core.types.messages import Role, Section, Source, ToolResultBlock
from governor_runtime.runtime import KICKOFF, REPROMPT, ReferenceRuntime
from governor_testkit.events import EventSink
from governor_testkit.gateway import FakeGateway
from governor_testkit.scripted_llm import ScriptedModelClient, call, finish, say

ECHO = "contract/echo"
FAIL = "contract/fail"
SLOW = "contract/slow"
SECRET = "contract/secret"

type MakeRuntime = Callable[..., tuple[ReferenceRuntime, ScriptedModelClient]]
type MakeSpec = Callable[..., PhaseSpec]
type MakeHooks = Callable[..., PhaseHooks]
type Opener = Callable[[PhaseSpec], AbstractAsyncContextManager[ToolSession]]


def _run(runtime: ReferenceRuntime, spec: PhaseSpec, hooks: PhaseHooks) -> PhaseOutcome:
    return asyncio.run(runtime.run_phase(spec, hooks))


def _results(request: ModelRequest) -> list[ToolResultBlock]:
    last = request.messages[-1]
    return [b for b in last.content if isinstance(b, ToolResultBlock)]


def _texts(request: ModelRequest) -> list[str]:
    last = request.messages[-1]
    return [b.text for b in last.content if isinstance(b, Section)]


class TestFinishing:
    def test_finish_ends_the_visit_with_trigger_reasoning_and_directive(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        directive: JsonObject = {
            "hypothesis": "h",
            "required_tools": [ECHO],
            "forbidden_tools": [FAIL],
        }
        runtime, model = make_runtime(
            [
                call(ECHO, {"text": "hi"}),
                finish("data_issue", arguments={"reasoning": "dirty", "directive": directive}),
            ]
        )
        outcome = _run(runtime, make_spec(), make_hooks())
        assert outcome.trigger == "data_issue"
        assert outcome.summary == "dirty"
        assert outcome.directive == BacktrackDirective.model_validate(directive)
        assert outcome.exited_by is None
        assert outcome.stats.turns == 2
        assert outcome.stats.tool_calls == 1
        model.assert_exhausted()

    def test_every_system_section_goes_to_the_model_unchanged(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        spec = make_spec()
        runtime, model = make_runtime([finish("success")])
        _run(runtime, spec, make_hooks())
        request = model.requests[0]
        assert request.system == spec.system
        assert request.model == spec.model
        # With no messages in the spec the runtime opens with its kickoff turn.
        assert [m.role for m in request.messages] == [Role.USER]
        assert _texts(request) == [KICKOFF]
        assert {t.name for t in request.tools} >= {ECHO, FAIL, SLOW, spec.finish_tool.name}
        assert SECRET not in {t.name for t in request.tools}

    def test_spec_messages_open_the_conversation(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        from governor_core.types.messages import Message

        opening = Message(
            role=Role.USER, content=(Section(text="Ledger summary.", source=Source.TOOL_RESULT),)
        )
        runtime, model = make_runtime([finish("success")])
        _run(runtime, make_spec(messages=(opening,)), make_hooks())
        assert model.requests[0].messages == (opening,)

    def test_finish_tool_schema_lists_the_triggers(self, make_spec: MakeSpec) -> None:
        schema = make_spec().finish_tool.input_schema
        properties = schema["properties"]
        assert isinstance(properties, dict)
        assert properties["trigger"] == {
            "type": "string",
            "enum": ["success", "data_issue", "below_threshold"],
        }


class TestInvalidTriggers:
    def test_invalid_then_valid_completes_with_the_valid_trigger(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, model = make_runtime([finish("bogus"), finish("success")], strict=False)
        outcome = _run(runtime, make_spec(), make_hooks())
        assert outcome.trigger == "success"
        rejection = _results(model.requests[1])[0]
        assert rejection.result.is_error
        assert "'bogus' is not a valid transition" in rejection.result.text
        assert "['success', 'data_issue', 'below_threshold']" in rejection.result.text

    def test_two_invalid_then_valid_stays_under_the_cap(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, _ = make_runtime([finish("bogus"), finish("bogus"), finish("success")])
        outcome = _run(runtime, make_spec(), make_hooks())
        assert outcome.trigger == "success"
        # The phase span's governor.phase.invalid_trigger_count (span contract, 1.6).
        assert outcome.stats.invalid_triggers == 2

    def test_a_persistent_invalid_trigger_is_returned_after_the_cap(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, model = make_runtime([finish("bogus")] * 3)
        outcome = _run(runtime, make_spec(), make_hooks())
        # As GOVERNOR's specialist did, so the engine's invalid-transition path decides.
        assert outcome.trigger == "bogus"
        assert outcome.exited_by == "InvalidTriggerGate"
        # The tripping call counts too, as GOVERNOR's invalid_trigger_count did.
        assert outcome.stats.invalid_triggers == 3
        model.assert_exhausted()

    def test_a_malformed_trigger_exits_with_the_stuck_trigger(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, _ = make_runtime([finish("Not A Trigger")] * 3)
        assert _run(runtime, make_spec(), make_hooks()).trigger == "data_issue"

    def test_unparseable_finish_arguments_are_rejected(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, model = make_runtime(
            [
                finish("success", arguments={"directive": {"required_tools": ["no_target"]}}),
                finish("success"),
            ]
        )
        assert _run(runtime, make_spec(), make_hooks()).trigger == "success"
        rejected = _results(model.requests[1])[0].result
        assert rejected.is_error
        assert "do not parse" in rejected.text


class TestSilence:
    def test_forces_the_stuck_trigger_after_a_silent_streak(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, model = make_runtime([say("thinking"), say("still"), say("more")])
        outcome = _run(runtime, make_spec(), make_hooks())
        assert outcome.trigger == "data_issue"
        assert outcome.exited_by == "SilenceGate"
        # Each silent turn is answered with the re-prompt.
        assert _texts(model.requests[1]) == [REPROMPT]
        model.assert_exhausted()

    def test_a_tool_call_resets_the_silent_count(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, _ = make_runtime(
            [say("a"), say("b"), call(ECHO, {"text": "x"}), say("c"), say("d"), finish("success")]
        )
        assert _run(runtime, make_spec(), make_hooks()).trigger == "success"


class TestConsecutiveErrors:
    def test_forces_the_stuck_trigger_after_five_errors(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, model = make_runtime([call(FAIL, {"reason": "no"})] * 5)
        outcome = _run(runtime, make_spec(), make_hooks())
        assert outcome.trigger == "data_issue"
        assert outcome.exited_by == "ConsecutiveErrorsGate"
        assert outcome.stats.tool_errors == 5
        model.assert_exhausted()

    def test_refused_calls_count_as_errors_without_spending_tool_calls(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        directive = BacktrackDirective.model_validate(
            {"hypothesis": "h", "forbidden_tools": [FAIL]}
        )
        script = [call(FAIL, {"reason": "no"})] * 3 + [call("no-such-name")] * 2
        runtime, model = make_runtime(script, strict=False)
        outcome = _run(runtime, make_spec(directive=directive), make_hooks())
        assert outcome.exited_by == "ConsecutiveErrorsGate"
        assert outcome.stats.tool_errors == 5 and outcome.stats.tool_calls == 0
        model.assert_exhausted()

    def test_a_success_resets_the_count(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        script = [call(FAIL, {"reason": "no"})] * 4 + [call(ECHO, {"text": "ok"})]
        script += [call(FAIL, {"reason": "no"})] * 4 + [finish("success")]
        runtime, _ = make_runtime(script)
        assert _run(runtime, make_spec(), make_hooks()).trigger == "success"

    def test_a_denial_is_an_error_result_the_model_can_recover_from(
        self,
        make_runtime: MakeRuntime,
        make_spec: MakeSpec,
        make_hooks: MakeHooks,
        gateway: FakeGateway,
    ) -> None:
        runtime, model = make_runtime([call(SECRET), finish("success")], strict=False)
        assert _run(runtime, make_spec(), make_hooks()).trigger == "success"
        denied = _results(model.requests[1])[0].result
        assert denied.is_error
        assert "denied" in denied.text
        assert gateway.call_log.all[-1].status.value == "denied"


class TestBudgets:
    def test_a_spent_tool_call_budget_ends_the_visit_before_the_next_call(
        self,
        make_runtime: MakeRuntime,
        make_spec: MakeSpec,
        make_hooks: MakeHooks,
        gateway: FakeGateway,
    ) -> None:
        runtime, _ = make_runtime(
            [call(ECHO, {"text": "1"}), call(ECHO, {"text": "2"}), call(ECHO, {"text": "3"})]
        )
        outcome = _run(runtime, make_spec(budgets=Budgets(tool_calls=2)), make_hooks())
        assert outcome.trigger is None
        assert outcome.exhausted is BudgetDimension.TOOL_CALLS
        assert outcome.stats.tool_calls == 2
        assert len(gateway.call_log.all) == 2

    def test_a_spent_tool_call_budget_still_lets_the_model_finish(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, _ = make_runtime([call(ECHO, {"text": "1"}), finish("success")])
        outcome = _run(runtime, make_spec(budgets=Budgets(tool_calls=1)), make_hooks())
        assert outcome.trigger == "success"

    def test_the_turn_budget_counts_model_calls(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, model = make_runtime([call(ECHO, {"text": "1"}), call(ECHO, {"text": "2"})])
        outcome = _run(runtime, make_spec(budgets=Budgets(turns=2)), make_hooks())
        assert outcome.exhausted is BudgetDimension.TURNS
        assert len(model.requests) == 2

    def test_the_cost_budget_counts_metered_cost(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        from decimal import Decimal

        spent = Cost(usd=Decimal("0.6"))
        runtime, _ = make_runtime(
            [call(ECHO, {"text": "1"}, cost=spent), call(ECHO, {"text": "2"}, cost=spent)] * 2
        )
        outcome = _run(runtime, make_spec(budgets=Budgets(cost_usd=1.0)), make_hooks())
        assert outcome.exhausted is BudgetDimension.COST
        assert outcome.cost.usd == Decimal("1.2")

    def test_a_spent_turn_budget_ends_the_visit_when_tool_calls_are_spent_too(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        # Both budgets run out on the first turn. The tool-call budget lets
        # the model finish, but the spent turn budget must still stop the
        # second model call (before 3.5 it was hidden behind the tool calls).
        runtime, model = make_runtime([call(ECHO, {"text": "1"}), finish("success")])
        outcome = _run(runtime, make_spec(budgets=Budgets(tool_calls=1, turns=1)), make_hooks())
        assert outcome.exhausted is BudgetDimension.TURNS
        assert len(model.requests) == 1

    def test_a_calls_own_timeout_is_not_reported_as_the_deadline(
        self, opener: Opener, bus: EventBus, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        class _Hang:
            async def complete(self, request: ModelRequest) -> ModelResponse:
                await asyncio.Event().wait()
                raise AssertionError("unreachable")

        model = decorate(_Hang(), Timeout(0.01), port="model")
        runtime = ReferenceRuntime(model, opener, bus)
        future = datetime.now(UTC) + timedelta(minutes=5)
        spec = make_spec(budgets=Budgets(deadline_seconds=300), deadline=future)
        with pytest.raises(PortTimeoutError):
            _run(runtime, spec, make_hooks())

    def test_a_passed_deadline_ends_the_visit_before_any_model_call(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, model = make_runtime([finish("success")])
        past = datetime.now(UTC) - timedelta(seconds=1)
        outcome = _run(
            runtime, make_spec(budgets=Budgets(deadline_seconds=60), deadline=past), make_hooks()
        )
        assert outcome.exhausted is BudgetDimension.DEADLINE
        assert model.requests == []

    def test_job_polls_cost_no_turn_and_no_budget(
        self,
        make_runtime: MakeRuntime,
        make_spec: MakeSpec,
        make_hooks: MakeHooks,
        gateway: FakeGateway,
    ) -> None:
        runtime, model = make_runtime(
            [call(SLOW, {"text": "later", "polls": 3}), finish("success")]
        )
        outcome = _run(runtime, make_spec(budgets=Budgets(tool_calls=1)), make_hooks())
        assert outcome.trigger == "success"
        assert outcome.stats.tool_calls == 1
        assert len(model.requests) == 2
        result = _results(model.requests[1])[0].result
        assert result.structured_content == {"text": "later"}
        polls = [r for r in gateway.call_log.all if r.job_status]
        assert len(polls) == 4


class TestDirective:
    def test_a_forbidden_tool_is_refused_without_reaching_the_gateway(
        self,
        make_runtime: MakeRuntime,
        make_spec: MakeSpec,
        make_hooks: MakeHooks,
        gateway: FakeGateway,
        sink: EventSink,
    ) -> None:
        directive = BacktrackDirective(forbidden_tools=frozenset({QualifiedTool.parse(ECHO)}))
        runtime, model = make_runtime([call(ECHO, {"text": "x"}), finish("success")])
        outcome = _run(runtime, make_spec(directive=directive), make_hooks())
        assert outcome.trigger == "success"
        refused = _results(model.requests[1])[0].result
        assert refused.is_error
        assert "forbidden by the inbound directive" in refused.text
        assert gateway.call_log.all == ()
        assert outcome.stats.tool_calls == 0
        # The audit does not look for it in the gateway's record (plan 2.4).
        [event] = sink.of_type(ToolCalled)
        assert not event.reached_gateway

    def test_success_waits_for_every_required_tool(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        directive = BacktrackDirective(required_tools=frozenset({QualifiedTool.parse(ECHO)}))
        runtime, model = make_runtime(
            [finish("success"), call(ECHO, {"text": "x"}), finish("success")]
        )
        outcome = _run(runtime, make_spec(directive=directive), make_hooks())
        assert outcome.trigger == "success"
        rejected = _results(model.requests[1])[0].result
        assert rejected.is_error
        assert "['contract/echo']" in rejected.text
        assert "['data_issue', 'below_threshold']" in rejected.text

    def test_a_backtrack_is_not_held_by_required_tools(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        directive = BacktrackDirective(required_tools=frozenset({QualifiedTool.parse(ECHO)}))
        runtime, _ = make_runtime([finish("below_threshold")])
        outcome = _run(runtime, make_spec(directive=directive), make_hooks())
        assert outcome.trigger == "below_threshold"


class _Refusals(BaseGate):
    """Injects a note after every error, to check injection placement."""

    emits: ClassVar[frozenset[RuntimeCapability]] = frozenset({RuntimeCapability.INJECT})

    def after_tool(self, event: AfterTool) -> GateDecision:
        if event.result.is_error:
            return Inject(sections=(Section(text="That failed.", source=Source.GATE),))
        return CONTINUE


class TestGatesAndEvents:
    def test_an_injection_follows_the_tool_results(
        self, make_runtime: MakeRuntime, make_spec: MakeSpec, make_hooks: MakeHooks
    ) -> None:
        runtime, model = make_runtime([call(FAIL, {"reason": "no"}), finish("success")])
        _run(runtime, make_spec(), make_hooks(_Refusals()))
        last = model.requests[1].messages[-1]
        assert isinstance(last.content[0], ToolResultBlock)
        assert _texts(model.requests[1]) == ["That failed."]

    def test_each_gateway_call_publishes_a_tool_called_event(
        self,
        make_runtime: MakeRuntime,
        make_spec: MakeSpec,
        make_hooks: MakeHooks,
        sink: EventSink,
    ) -> None:
        runtime, _ = make_runtime(
            [call(ECHO, {"text": "x"}), call(FAIL, {"reason": "r"}), finish("success")]
        )
        _run(runtime, make_spec(), make_hooks())
        events = sink.of_type(ToolCalled)
        assert [(e.tool, e.is_error) for e in events] == [(ECHO, False), (FAIL, True)]
        assert all(e.reached_gateway for e in events)
        assert events[0].structured_content == {"text": "x"}
        # Previews for the phase span's tool log (span contract, 1.6).
        assert events[0].arguments_preview == '{"text": "x"}'
        assert events[0].result_preview == '{"text":"x"}'
        assert all(e.run_id == "run-1" and e.phase == "Work" and e.visit == 0 for e in events)

    def test_long_results_are_cut_for_the_model_only(
        self,
        opener: object,
        bus: object,
        make_spec: MakeSpec,
        make_hooks: MakeHooks,
        sink: EventSink,
    ) -> None:
        from governor_core.events import EventBus

        assert isinstance(bus, EventBus)
        model = ScriptedModelClient([call(ECHO, {"text": "y" * 50}), finish("success")])
        runtime = ReferenceRuntime(model, opener, bus, max_tool_result_chars=10)  # type: ignore[arg-type]  # the fixture is an opener
        _run(runtime, make_spec(), make_hooks())
        shown = _results(model.requests[1])[0].result.text
        full = '{"text":"' + "y" * 50 + '"}'
        assert shown == f"{full[:10]}\n\n[... truncated, {len(full)} chars total]"
        assert sink.of_type(ToolCalled)[0].structured_content == {"text": "y" * 50}
