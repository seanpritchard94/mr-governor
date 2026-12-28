"""The ``AgentRuntime`` contract.

:class:`AgentRuntimeContract` is the port's shape, for any runtime (the
core's stub included): its ``runtime`` fixture runs :func:`contract_spec`'s
visit to a valid outcome. :class:`AgentLoopContract` adds the duties of a
runtime that runs a model loop, which both shipped runtimes run (plan 7.3).

An ``AgentLoopContract`` suite implements ``build_runtime``: given a ``ModelClient``, a session
opener and an event bus, it returns the runtime under test, which must drive
its model through that client (the Pydantic AI runtime does so with
``governor_runtime_pydantic_ai.client_models``). Every test scripts the model
with :class:`~governor_testkit.scripted_llm.ScriptedModelClient` and serves
the tools from the core's ``StubToolSession`` (``contract/echo`` answers,
``contract/fail`` fails, any other name is denied as at the gateway), so the
same script runs on every runtime.

The contract checks what the engine and the gates rely on, whatever harness
runs the loop (architecture 7.7, plan 7.3):

- a visit ends with a trigger the phase declares, a gate's exit or a spent
  budget, and reports its cost and counts;
- tool calls reach the session one at a time, their results (and failures,
  and denials, even of a tool the visit was not given) reach the model as
  tool results, and each call is published as a ``ToolCalled`` event;
- the runtime rejects a finish call whose trigger the phase does not
  declare, or whose success comes before the directive's required tools,
  and asks again; :class:`~governor_core.gates.InvalidTriggerGate` only
  counts and exits (decision record 0003, note 2);
- it counts the finish calls it rejects in a row, any successful tool call
  resetting the count, and shows the count to the gates, so
  :class:`~governor_core.gates.RejectedFinishGate` ends a visit that cannot
  finish before another model call (decision record 0027);
- a text answer is re-prompted, never taken as a finish, so
  :class:`~governor_core.gates.SilenceGate` can end a silent visit on any
  runtime (decision record 0027);
- a tool the directive forbids is refused without reaching the session;
- ``Exit`` from ``before_model`` makes no model call, ``Exit`` from
  ``after_tool`` makes no further one, and ``Inject`` reaches the next
  request;
- a spent tool-call budget still lets the model finish, a further counted
  call ends the visit, and a spent turn budget ends it before the next turn.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field

import pytest
from pydantic import HttpUrl, SecretStr

from governor_core.budget import BudgetDimension
from governor_core.events import EventBus, ToolCalled
from governor_core.gates import InvalidTriggerGate, RejectedFinishGate, SilenceGate
from governor_core.hooks import (
    CONTINUE,
    AfterTool,
    BaseGate,
    BeforeModel,
    Exit,
    GateDecision,
    Inject,
    PhaseGate,
    PhaseHooks,
    RuntimeCapability,
)
from governor_core.lifecycle.schema import Budgets
from governor_core.policy.names import QualifiedTool
from governor_core.ports.model import ModelClient, ModelRequest
from governor_core.ports.runtime import AgentRuntime, PhaseOutcome, PhaseSpec
from governor_core.ports.tools import StubToolSession, ToolSession
from governor_core.types.directives import BacktrackDirective
from governor_core.types.messages import Section, Source, ToolResultBlock
from governor_core.types.tools import ToolResult, ToolSpec
from governor_testkit.contracts._support import run
from governor_testkit.contracts.tools import ECHO, FAIL, stub_results
from governor_testkit.scripted_llm import (
    FINISH_TOOL,
    ScriptedModelClient,
    ScriptStep,
    call,
    finish,
    say,
)

__all__ = [
    "CONTRACT_TRIGGERS",
    "AgentLoopContract",
    "AgentRuntimeContract",
    "RuntimeFactory",
    "SessionOpener",
    "contract_spec",
]

CONTRACT_TRIGGERS = ("success", "data_issue")

type SessionOpener = Callable[[PhaseSpec], AbstractAsyncContextManager[ToolSession]]

type RuntimeFactory = Callable[[ModelClient, SessionOpener, EventBus], AgentRuntime]
"""Builds the runtime under test around a scripted model, a session opener and a bus."""


def contract_spec(**changes: object) -> PhaseSpec:
    """One phase visit, with no budgets and no deadline unless ``changes`` set them."""
    spec = PhaseSpec(
        run_id="contract-run",
        phase="Contract",
        visit=0,
        system=(Section(text="Finish the phase.", source=Source.INSTRUCTION),),
        mcp_url=HttpUrl("http://gateway.invalid/runs/contract-run/mcp"),
        token=SecretStr("contract-token"),
        model_tier="standard",
        model="contract-model",
        triggers=CONTRACT_TRIGGERS,
        finish_tool=ToolSpec(
            name=FINISH_TOOL,
            input_schema={
                "type": "object",
                "properties": {"trigger": {"type": "string", "enum": list(CONTRACT_TRIGGERS)}},
                "required": ["trigger"],
            },
        ),
    )
    # Revalidated, so a change the port's validators refuse fails here too.
    return PhaseSpec.model_validate({**dict(spec), **changes}) if changes else spec


@dataclass
class _Visit:
    """One contract visit's world: the scripted model, the stub session and the events."""

    model: ScriptedModelClient
    session: StubToolSession = field(default_factory=lambda: StubToolSession(stub_results()))
    events: list[ToolCalled] = field(default_factory=list)
    bus: EventBus = field(default_factory=EventBus)

    def __post_init__(self) -> None:
        self.bus.subscribe(ToolCalled, self.events.append)

    def open_session(self, spec: PhaseSpec) -> AbstractAsyncContextManager[ToolSession]:
        @asynccontextmanager
        async def opened() -> AsyncIterator[ToolSession]:
            yield self.session

        return opened()


def _results(request: ModelRequest) -> list[ToolResult]:
    """The tool results in a request's last user turn, in order."""
    last = request.messages[-1]
    return [b.result for b in last.content if isinstance(b, ToolResultBlock)]


def _texts(request: ModelRequest) -> str:
    return "\n".join(
        block.text for m in request.messages for block in m.content if isinstance(block, Section)
    )


class _ExitBeforeModel(BaseGate):
    def before_model(self, event: BeforeModel) -> GateDecision:
        return Exit(trigger="data_issue", reason="contract: exit before the first call")


class _ExitAfterTool(BaseGate):
    def after_tool(self, event: AfterTool) -> GateDecision:
        return Exit(trigger="data_issue", reason="contract: exit after a tool")


class _InjectAfterTool(BaseGate):
    TEXT = "contract: a reminder from a gate"

    def __init__(self) -> None:
        self._done = False

    def after_tool(self, event: AfterTool) -> GateDecision:
        if self._done:
            return CONTINUE
        self._done = True
        return Inject(sections=(Section(text=self.TEXT, source=Source.GATE),))


class AgentRuntimeContract:
    """The port: any runtime, model-driven or not."""

    @pytest.fixture
    def runtime(self) -> AgentRuntime:
        raise NotImplementedError("override runtime")

    def test_satisfies_the_protocol(self, runtime: AgentRuntime) -> None:
        assert isinstance(runtime, AgentRuntime)

    def test_declares_capabilities(self, runtime: AgentRuntime) -> None:
        capabilities = runtime.capabilities
        assert isinstance(capabilities, frozenset)
        assert all(isinstance(c, RuntimeCapability) for c in capabilities)

    def test_a_visit_ends_with_a_declared_trigger_or_a_spent_budget(
        self, runtime: AgentRuntime
    ) -> None:
        spec = contract_spec()
        outcome = run(runtime.run_phase(spec, PhaseHooks()))
        assert isinstance(outcome, PhaseOutcome)
        if outcome.trigger is not None:
            assert outcome.trigger in spec.triggers
        else:
            assert outcome.exhausted is not None
        assert outcome.cost.usd >= 0


class AgentLoopContract(AgentRuntimeContract):
    """A runtime that runs a model loop: the same scripts on every harness."""

    @pytest.fixture
    def build_runtime(self) -> RuntimeFactory:
        raise NotImplementedError("override build_runtime")

    @pytest.fixture
    def runtime(self, build_runtime: RuntimeFactory) -> AgentRuntime:
        visit = _Visit(ScriptedModelClient([call(str(ECHO), {"text": "hello"}), finish("success")]))
        return build_runtime(visit.model, visit.open_session, visit.bus)

    def _run(
        self,
        build_runtime: RuntimeFactory,
        script: Iterable[ScriptStep],
        *,
        spec: PhaseSpec | None = None,
        gates: tuple[PhaseGate, ...] = (),
        strict_tools: bool = True,
    ) -> tuple[PhaseOutcome, _Visit]:
        visit = _Visit(ScriptedModelClient(script, strict_tools=strict_tools))
        runtime = build_runtime(visit.model, visit.open_session, visit.bus)
        outcome = run(runtime.run_phase(spec or contract_spec(), PhaseHooks(gates)))
        return outcome, visit

    # ----- tools -----------------------------------------------------------------

    def test_a_tool_call_reaches_the_session_and_its_result_the_model(
        self, build_runtime: RuntimeFactory
    ) -> None:
        outcome, visit = self._run(
            build_runtime, [call(str(ECHO), {"text": "hello"}), finish("success")]
        )
        assert outcome.trigger == "success"
        assert [c.name for c in visit.session.calls] == [str(ECHO)]
        assert visit.session.calls[0].arguments == {"text": "hello"}
        assert len(visit.model.requests) == 2
        offered = {t.name for t in visit.model.requests[0].tools}
        assert {str(ECHO), FINISH_TOOL} <= offered
        (result,) = _results(visit.model.requests[1])
        assert result.text == "hello" and not result.is_error
        assert outcome.stats.tool_calls == 1 and outcome.stats.tool_errors == 0
        assert outcome.stats.turns == 2
        assert [(e.tool, e.is_error) for e in visit.events] == [(str(ECHO), False)]

    def test_a_failed_tool_is_an_error_result_and_counted(
        self, build_runtime: RuntimeFactory
    ) -> None:
        outcome, visit = self._run(build_runtime, [call(str(FAIL)), finish("data_issue")])
        assert outcome.trigger == "data_issue"
        (result,) = _results(visit.model.requests[1])
        assert result.is_error and "it failed" in result.text
        assert outcome.stats.tool_errors == 1
        assert [(e.tool, e.is_error) for e in visit.events] == [(str(FAIL), True)]

    def test_a_tool_the_visit_was_not_given_is_an_error_and_counted(
        self, build_runtime: RuntimeFactory
    ) -> None:
        outcome, visit = self._run(
            build_runtime,
            [call("contract/missing"), call(str(ECHO), {"text": "hello"}), finish("data_issue")],
            strict_tools=False,
        )
        assert outcome.trigger == "data_issue"
        # The model sees the gateway's denial, whoever's loop it runs in, and
        # still sees it in the requests after.
        (result,) = _results(visit.model.requests[1])
        assert result.is_error and "denied" in result.text
        later = [
            b.result
            for m in visit.model.requests[2].messages
            for b in m.content
            if isinstance(b, ToolResultBlock)
        ]
        assert later[0] == result
        assert outcome.stats.tool_errors == 1
        assert [(e.tool, e.is_error) for e in visit.events] == [
            ("contract/missing", True),
            (str(ECHO), False),
        ]

    def test_a_tool_the_directive_forbids_never_reaches_the_session(
        self, build_runtime: RuntimeFactory
    ) -> None:
        spec = contract_spec(directive=BacktrackDirective(forbidden_tools=frozenset({ECHO})))
        outcome, visit = self._run(
            build_runtime, [call(str(ECHO), {"text": "hello"}), finish("data_issue")], spec=spec
        )
        assert outcome.trigger == "data_issue"
        assert visit.session.calls == []
        (result,) = _results(visit.model.requests[1])
        assert result.is_error and "forbidden" in result.text

    # ----- the finish call -----------------------------------------------------------

    def test_an_undeclared_trigger_is_rejected_and_the_model_asked_again(
        self, build_runtime: RuntimeFactory
    ) -> None:
        outcome, visit = self._run(build_runtime, [finish("bogus"), finish("success")])
        assert outcome.trigger == "success"
        assert outcome.stats.invalid_triggers == 1
        assert len(visit.model.requests) == 2
        (rejection,) = _results(visit.model.requests[1])
        assert rejection.is_error

    def test_repeated_undeclared_triggers_end_the_visit_through_the_gate(
        self, build_runtime: RuntimeFactory
    ) -> None:
        gate = InvalidTriggerGate("data_issue")
        outcome, visit = self._run(
            build_runtime, [finish("Not a trigger!")] * 3 + [finish("success")], gates=(gate,)
        )
        assert outcome.trigger == "data_issue"
        assert outcome.exited_by == gate.name
        assert len(visit.model.requests) == 3
        assert visit.model.remaining == 1

    def test_success_before_a_required_tool_is_rejected(
        self, build_runtime: RuntimeFactory
    ) -> None:
        spec = contract_spec(directive=BacktrackDirective(required_tools=frozenset({ECHO})))
        outcome, visit = self._run(
            build_runtime,
            [finish("success"), call(str(ECHO), {"text": "hello"}), finish("success")],
            spec=spec,
        )
        assert outcome.trigger == "success"
        assert len(visit.model.requests) == 3
        (rejection,) = _results(visit.model.requests[1])
        assert rejection.is_error and str(ECHO) in rejection.text

    def test_rejected_finishes_end_the_visit_through_the_gate_before_another_call(
        self, build_runtime: RuntimeFactory
    ) -> None:
        # The 7.4 runaway: the directive requires a tool the phase cannot call,
        # so every success is rejected and the model resends it.
        unreachable = QualifiedTool(target="cleaning", tool="replace_values")
        spec = contract_spec(directive=BacktrackDirective(required_tools=frozenset({unreachable})))
        gate = RejectedFinishGate("data_issue")
        outcome, visit = self._run(build_runtime, [finish("success")] * 5, spec=spec, gates=(gate,))
        assert outcome.trigger == "data_issue"
        assert outcome.exited_by == gate.name
        assert len(visit.model.requests) == 3
        assert visit.model.remaining == 2

    def test_a_successful_tool_call_resets_the_rejected_finish_count(
        self, build_runtime: RuntimeFactory
    ) -> None:
        unreachable = QualifiedTool(target="cleaning", tool="replace_values")
        spec = contract_spec(directive=BacktrackDirective(required_tools=frozenset({unreachable})))
        outcome, visit = self._run(
            build_runtime,
            [
                finish("success"),
                finish("success"),
                call(str(ECHO), {"text": "hello"}),
                finish("success"),
                finish("success"),
                finish("data_issue"),
            ],
            spec=spec,
            gates=(RejectedFinishGate("data_issue"),),
        )
        assert outcome.trigger == "data_issue"
        assert outcome.exited_by is None
        visit.model.assert_exhausted()

    def test_a_failed_tool_call_does_not_reset_the_rejected_finish_count(
        self, build_runtime: RuntimeFactory
    ) -> None:
        unreachable = QualifiedTool(target="cleaning", tool="replace_values")
        spec = contract_spec(directive=BacktrackDirective(required_tools=frozenset({unreachable})))
        gate = RejectedFinishGate("data_issue")
        outcome, visit = self._run(
            build_runtime,
            [finish("success"), call(str(FAIL)), finish("success"), finish("success"), say("x")],
            spec=spec,
            gates=(gate,),
        )
        assert outcome.exited_by == gate.name
        assert len(visit.model.requests) == 4

    def test_a_text_answer_is_reprompted_not_taken_as_a_finish(
        self, build_runtime: RuntimeFactory
    ) -> None:
        outcome, visit = self._run(build_runtime, [say("Thinking it over."), finish("success")])
        assert outcome.trigger == "success"
        assert len(visit.model.requests) == 2

    def test_silent_turns_end_the_visit_through_the_silence_gate(
        self, build_runtime: RuntimeFactory
    ) -> None:
        gate = SilenceGate("data_issue")
        outcome, visit = self._run(
            build_runtime, [say("Hmm.")] * 3 + [finish("success")], gates=(gate,)
        )
        assert outcome.trigger == "data_issue"
        assert outcome.exited_by == gate.name
        assert len(visit.model.requests) == 3
        assert visit.model.remaining == 1

    # ----- gates -------------------------------------------------------------------

    def test_an_exit_before_the_model_makes_no_model_call(
        self, build_runtime: RuntimeFactory
    ) -> None:
        gate = _ExitBeforeModel()
        outcome, visit = self._run(build_runtime, [finish("success")], gates=(gate,))
        assert outcome.trigger == "data_issue"
        assert outcome.exited_by == gate.name
        assert visit.model.requests == []

    def test_an_exit_after_a_tool_makes_no_further_model_call(
        self, build_runtime: RuntimeFactory
    ) -> None:
        gate = _ExitAfterTool()
        outcome, visit = self._run(
            build_runtime, [call(str(ECHO), {"text": "hello"}), finish("success")], gates=(gate,)
        )
        assert outcome.trigger == "data_issue"
        assert outcome.exited_by == gate.name
        assert len(visit.model.requests) == 1
        assert len(visit.session.calls) == 1

    def test_an_inject_reaches_the_next_request(self, build_runtime: RuntimeFactory) -> None:
        outcome, visit = self._run(
            build_runtime,
            [call(str(ECHO), {"text": "hello"}), finish("success")],
            gates=(_InjectAfterTool(),),
        )
        assert outcome.trigger == "success"
        assert _InjectAfterTool.TEXT not in _texts(visit.model.requests[0])
        assert _InjectAfterTool.TEXT in _texts(visit.model.requests[1])

    # ----- budgets -------------------------------------------------------------------

    def test_a_spent_tool_call_budget_still_lets_the_model_finish(
        self, build_runtime: RuntimeFactory
    ) -> None:
        spec = contract_spec(budgets=Budgets(tool_calls=1))
        outcome, visit = self._run(
            build_runtime, [call(str(ECHO), {"text": "hello"}), finish("success")], spec=spec
        )
        assert outcome.trigger == "success"
        assert outcome.stats.tool_calls == 1

    def test_a_call_past_the_tool_call_budget_ends_the_visit(
        self, build_runtime: RuntimeFactory
    ) -> None:
        spec = contract_spec(budgets=Budgets(tool_calls=1))
        outcome, visit = self._run(
            build_runtime,
            [
                call(str(ECHO), {"text": "hello"}),
                call(str(ECHO), {"text": "again"}),
                finish("success"),
            ],
            spec=spec,
        )
        assert outcome.trigger is None
        assert outcome.exhausted is BudgetDimension.TOOL_CALLS
        assert len(visit.session.calls) == 1
        assert visit.model.remaining == 1

    def test_a_spent_turn_budget_ends_the_visit_before_the_next_turn(
        self, build_runtime: RuntimeFactory
    ) -> None:
        spec = contract_spec(budgets=Budgets(turns=1))
        outcome, visit = self._run(
            build_runtime, [call(str(ECHO), {"text": "hello"}), finish("success")], spec=spec
        )
        assert outcome.trigger is None
        assert outcome.exhausted is BudgetDimension.TURNS
        assert len(visit.model.requests) == 1
