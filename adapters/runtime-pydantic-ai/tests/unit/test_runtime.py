"""``PydanticAIRuntime`` with Pydantic AI's ``FunctionModel`` and a stub gateway session."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from pydantic import HttpUrl, SecretStr
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from governor_core.budget import BudgetDimension
from governor_core.decorators.base import CallNext, PortCall
from governor_core.events import EventBus, ToolCalled
from governor_core.gates import generic_gates
from governor_core.hooks import (
    CONTINUE,
    AfterModel,
    AfterTool,
    BaseGate,
    BeforeModel,
    BeforeTool,
    Exit,
    GateDecision,
    Inject,
    PhaseHooks,
    RuntimeCapability,
)
from governor_core.lifecycle.schema import Budgets
from governor_core.model_catalog import ModelEntry, default_model_catalog
from governor_core.policy.names import QualifiedTool
from governor_core.ports.model import ModelRequestRefused
from governor_core.ports.runtime import PhaseSpec
from governor_core.ports.tools import StubToolSession, ToolSession
from governor_core.types.cost import Usage
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject
from governor_core.types.messages import Section, Source
from governor_core.types.tools import ToolResult, ToolSpec
from governor_runtime_pydantic_ai import (
    PYDANTIC_AI_CAPABILITIES,
    PydanticAIModelError,
    PydanticAIModelRefused,
    PydanticAIRuntime,
)

MODEL = "claude-haiku-5-5"
TRIGGERS = ("success", "data_issue")
ECHO = "contract/echo"
FAIL = "contract/fail"
ECHO_WIRE = "contract__echo"
FAIL_WIRE = "contract__fail"


def spec(**changes: Any) -> PhaseSpec:
    base: dict[str, Any] = {
        "run_id": "run-1",
        "phase": "Modeling",
        "visit": 0,
        "system": (
            Section(text="You are the modeler.", source=Source.INSTRUCTION),
            Section(text="Goal: fit a model.", source=Source.INSTRUCTION, key="goal"),
        ),
        "mcp_url": HttpUrl("https://gateway.invalid/runs/run-1/mcp"),
        "token": SecretStr("phase-token"),
        "model_tier": "standard",
        "model": MODEL,
        "triggers": TRIGGERS,
        "finish_tool": ToolSpec(
            name="signal_transition",
            input_schema={
                "type": "object",
                "properties": {
                    "trigger": {"type": "string", "enum": list(TRIGGERS)},
                    "reasoning": {"type": "string"},
                },
                "required": ["trigger"],
            },
        ),
    }
    base.update(changes)
    return PhaseSpec(**base)


def results() -> dict[str, ToolResult]:
    return {
        ECHO: ToolResult(text="hello", structured_content={"text": "hello"}),
        FAIL: ToolResult(text="it failed", is_error=True),
    }


type Step = ModelResponse | Callable[[list[ModelMessage], AgentInfo], ModelResponse]


class Script:
    """A ``FunctionModel`` that answers with the next step and records what it was sent."""

    def __init__(self, steps: Sequence[Step]) -> None:
        self.steps = list(steps)
        self.seen: list[list[ModelMessage]] = []
        self.infos: list[AgentInfo] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.seen.append(list(messages))
        self.infos.append(info)
        if not self.steps:
            raise AssertionError("the script is exhausted")
        step = self.steps.pop(0)
        return step if isinstance(step, ModelResponse) else step(messages, info)

    def factory(self) -> Callable[[PhaseSpec, ModelEntry], Any]:
        @asynccontextmanager
        async def open_model(s: PhaseSpec, entry: ModelEntry) -> AsyncIterator[Model]:
            yield FunctionModel(self, model_name=entry.id)

        return open_model


def tool(name: str, args: dict[str, Any] | None = None, call_id: str = "c1") -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart(name, args or {}, tool_call_id=call_id)],
        usage=RequestUsage(input_tokens=1000, output_tokens=100),
    )


def finish(trigger: str = "success", call_id: str = "f1", **more: Any) -> ModelResponse:
    return ModelResponse(
        parts=[
            ToolCallPart("signal_transition", {"trigger": trigger, **more}, tool_call_id=call_id)
        ],
        usage=RequestUsage(input_tokens=1000, output_tokens=100),
    )


def say(text: str) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(text)], usage=RequestUsage(input_tokens=10, output_tokens=10)
    )


class Harness:
    def __init__(self, steps: Sequence[Step], session: StubToolSession | None = None) -> None:
        self.script = Script(steps)
        self.session = session or StubToolSession(results())
        self.bus = EventBus()
        self.events: list[ToolCalled] = []
        self.bus.subscribe(ToolCalled, self.events.append)

    def runtime(self, **kwargs: Any) -> PydanticAIRuntime:
        @asynccontextmanager
        async def open_session(s: PhaseSpec) -> AsyncIterator[ToolSession]:
            yield self.session

        return PydanticAIRuntime(self.script.factory(), open_session, self.bus, **kwargs)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def texts(messages: Sequence[ModelMessage]) -> list[str]:
    """Every user prompt and tool return the model was sent, in order."""
    out: list[str] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    out.append(part.content)
                elif isinstance(part, ToolReturnPart):
                    out.append(f"return:{part.content}")
    return out


# ----- the happy path ---------------------------------------------------------------


def test_declares_every_capability() -> None:
    assert Harness([]).runtime().capabilities == frozenset(RuntimeCapability)
    assert PYDANTIC_AI_CAPABILITIES == frozenset(RuntimeCapability)


def test_a_visit_calls_a_tool_then_finishes() -> None:
    h = Harness([tool(ECHO_WIRE, {"text": "hi"}), finish("success", reasoning="done")])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks()))

    assert outcome.trigger == "success"
    assert outcome.summary == "done"
    assert outcome.stats.turns == 2
    assert outcome.stats.tool_calls == 1
    assert [c.name for c in h.session.calls] == [ECHO]
    assert h.session.calls[0].arguments == {"text": "hi"}
    # Priced from the catalog: 2 x (1000 input + 100 output) on Haiku 5.5.
    entry = default_model_catalog().require(MODEL)
    assert outcome.cost.usd == 2 * entry.cost_usd(Usage(input_tokens=1000, output_tokens=100))
    assert outcome.cost.usage == Usage(input_tokens=2000, output_tokens=200)
    [event] = h.events
    assert (event.tool, event.call_id, event.structured_content) == (ECHO, "c1", {"text": "hello"})


def test_the_model_sees_the_system_text_unchanged_and_wire_tool_names() -> None:
    h = Harness([finish()])
    run(h.runtime().run_phase(spec(), PhaseHooks()))
    info = h.script.infos[0]
    assert info.instructions == "You are the modeler.\n\nGoal: fit a model."
    assert sorted(t.name for t in info.function_tools) == [ECHO_WIRE, FAIL_WIRE]
    assert [t.name for t in info.output_tools] == ["signal_transition"]
    assert texts(h.script.seen[0]) == [
        "Begin the phase. Call tools to do its work, then call the finish tool."
    ]


def test_spec_messages_open_the_conversation() -> None:
    from governor_core.types.messages import Message, Role

    opening = Message(
        role=Role.USER,
        content=(
            Section(text="Here is the README.", source=Source.INSTRUCTION),
            Section(text="# Data", source=Source.README),
        ),
    )
    h = Harness([finish()])
    run(h.runtime().run_phase(spec(messages=(opening,)), PhaseHooks()))
    [prompt] = texts(h.script.seen[0])
    assert prompt.startswith('Here is the README.\n\n<data source="readme">')


def test_a_tool_result_is_cut_for_the_model_but_not_for_gates() -> None:
    long = ToolResult(text="x" * 50)
    seen: list[ToolResult] = []

    class Watch(BaseGate):
        def after_tool(self, event: AfterTool) -> GateDecision:
            seen.append(event.result)
            return CONTINUE

    h = Harness([tool(ECHO_WIRE), finish()], StubToolSession({ECHO: long}))
    run(h.runtime(max_tool_result_chars=10).run_phase(spec(), PhaseHooks([Watch()])))
    assert seen[0].text == "x" * 50
    assert texts(h.script.seen[1])[-1].startswith(
        "return:xxxxxxxxxx\n\n[... truncated, 50 chars total]"
    )


# ----- gates ------------------------------------------------------------------------


class Injector(BaseGate):
    def __init__(self, point: str, text: str) -> None:
        self.point = point
        self.text = text
        self.fired = False

    def _maybe(self, point: str) -> GateDecision:
        if point != self.point or self.fired:
            return CONTINUE
        self.fired = True
        return Inject(sections=(Section(text=self.text, source=Source.GATE),))

    def before_model(self, event: BeforeModel) -> GateDecision:
        return self._maybe("before_model")

    def after_model(self, event: AfterModel) -> GateDecision:
        return self._maybe("after_model")

    def before_tool(self, event: BeforeTool) -> GateDecision:
        return self._maybe("before_tool") if event.call.name == ECHO else CONTINUE

    def after_tool(self, event: AfterTool) -> GateDecision:
        return self._maybe("after_tool")


@pytest.mark.parametrize("point", ["before_tool", "after_tool"])
def test_a_tool_gate_injects_right_after_the_result(point: str) -> None:
    h = Harness([tool(ECHO_WIRE), finish()])
    run(h.runtime().run_phase(spec(), PhaseHooks([Injector(point, "Mind the leakage.")])))
    assert [c.name for c in h.session.calls] == [ECHO]  # an Inject does not skip the call
    assert texts(h.script.seen[1])[-2:] == ["return:hello", "Mind the leakage."]


def test_before_model_injects_into_the_request_being_sent() -> None:
    h = Harness([finish()])
    run(h.runtime().run_phase(spec(), PhaseHooks([Injector("before_model", "Remember the goal.")])))
    assert texts(h.script.seen[0])[-1] == "Remember the goal."


def test_after_model_injects_before_the_next_model_call() -> None:
    h = Harness([tool(ECHO_WIRE), finish()])
    run(h.runtime().run_phase(spec(), PhaseHooks([Injector("after_model", "Scorecard: 0.81.")])))
    assert "Scorecard: 0.81." in texts(h.script.seen[1])


class Exiter(BaseGate):
    def __init__(self, point: str) -> None:
        self.point = point

    def _exit(self, point: str) -> GateDecision:
        return Exit(trigger="data_issue", reason=point) if point == self.point else CONTINUE

    def before_model(self, event: BeforeModel) -> GateDecision:
        return self._exit("before_model")

    def after_model(self, event: AfterModel) -> GateDecision:
        return self._exit("after_model")

    def before_tool(self, event: BeforeTool) -> GateDecision:
        return self._exit("before_tool")

    def after_tool(self, event: AfterTool) -> GateDecision:
        return self._exit("after_tool")


@pytest.mark.parametrize(
    ("point", "model_calls", "tool_calls"),
    [("before_model", 0, 0), ("after_model", 1, 0), ("before_tool", 1, 0), ("after_tool", 1, 1)],
)
def test_a_gate_exit_ends_the_visit(point: str, model_calls: int, tool_calls: int) -> None:
    h = Harness([tool(ECHO_WIRE), finish()])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks([Exiter(point)])))
    assert outcome.trigger == "data_issue"
    assert outcome.exited_by == "Exiter"
    assert outcome.summary == point
    assert len(h.script.seen) == model_calls
    assert len(h.session.calls) == tool_calls
    assert outcome.stats.turns == model_calls


def test_the_finish_tool_gets_before_tool_and_never_after_tool() -> None:
    points: list[str] = []

    class Watch(BaseGate):
        def before_tool(self, event: BeforeTool) -> GateDecision:
            points.append(f"before:{event.call.name}")
            return CONTINUE

        def after_tool(self, event: AfterTool) -> GateDecision:
            points.append(f"after:{event.call.name}")
            return CONTINUE

    h = Harness([tool(ECHO_WIRE), finish()])
    run(h.runtime().run_phase(spec(), PhaseHooks([Watch()])))
    assert points == [f"before:{ECHO}", f"after:{ECHO}", "before:signal_transition"]


def test_before_model_sees_the_conversation_so_far() -> None:
    seen: list[int] = []

    class Watch(BaseGate):
        def before_model(self, event: BeforeModel) -> GateDecision:
            seen.append(len(event.messages))
            return CONTINUE

    h = Harness([tool(ECHO_WIRE), finish()])
    run(h.runtime().run_phase(spec(), PhaseHooks([Watch()])))
    # Kickoff; then kickoff, the assistant's call and the user turn with its result.
    assert seen == [1, 3]


# ----- the finish tool ----------------------------------------------------------------


def test_an_undeclared_trigger_is_rejected_and_the_model_asked_again() -> None:
    h = Harness([finish("below_threshold"), finish("success")])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks()))
    assert outcome.trigger == "success"
    assert outcome.stats.invalid_triggers == 1
    rejection = texts(h.script.seen[1])[-1]
    assert "trigger 'below_threshold' is not a valid transition for phase Modeling" in rejection


def test_the_invalid_trigger_gate_exits_on_the_third_attempt() -> None:
    h = Harness([finish("nope", call_id=f"f{i}") for i in range(3)])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks(generic_gates("data_issue"))))
    assert outcome.trigger == "nope"
    assert outcome.exited_by == "InvalidTriggerGate"
    assert outcome.stats.invalid_triggers == 3


def test_a_finish_call_that_does_not_parse_is_rejected() -> None:
    h = Harness([finish("success", surprise=1), finish("success")])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks()))
    assert outcome.trigger == "success"
    assert "its arguments do not parse" in texts(h.script.seen[1])[-1]


def test_a_directive_forbids_and_requires_tools() -> None:
    directive = BacktrackDirective.model_validate(
        {
            "hypothesis": "h",
            "rationale": "r",
            "forbidden_tools": [FAIL],
            "required_tools": [ECHO],
        }
    )
    h = Harness(
        [
            tool(FAIL_WIRE),
            finish("success", call_id="f1"),
            tool(ECHO_WIRE, call_id="c2"),
            finish("success", call_id="f2"),
        ]
    )
    outcome = run(h.runtime().run_phase(spec(directive=directive), PhaseHooks()))
    assert outcome.trigger == "success"
    assert [c.name for c in h.session.calls] == [ECHO]  # the forbidden call never left
    # ... and its event says so, so the audit does not look for it (plan 2.4).
    assert [(e.tool, e.reached_gateway) for e in h.events] == [(FAIL, False), (ECHO, True)]
    assert "is forbidden by the inbound directive" in texts(h.script.seen[1])[-1]
    assert "requires these tools to be called in this phase first" in texts(h.script.seen[2])[-1]


# ----- failures and silence ------------------------------------------------------------


def test_a_tool_error_reaches_after_tool_and_the_model_as_a_failure() -> None:
    errors: list[bool] = []

    class Watch(BaseGate):
        def after_tool(self, event: AfterTool) -> GateDecision:
            errors.append(event.result.is_error)
            return CONTINUE

    h = Harness([tool(FAIL_WIRE), finish()])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks([Watch()])))
    assert errors == [True]
    assert outcome.stats.tool_errors == 1
    [failed] = [
        p
        for m in h.script.seen[1]
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    ]
    assert (failed.content, failed.outcome) == ("it failed", "failed")


def test_a_gateway_denial_is_an_error_result() -> None:
    h = Harness(
        [tool(ECHO_WIRE), finish()],
        StubToolSession({FAIL: ToolResult(text="x")}, specs=[ToolSpec(name=ECHO)]),
    )
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks()))
    assert outcome.stats.tool_errors == 1
    assert "The gateway denied contract/echo" in texts(h.script.seen[1])[-1]


def test_consecutive_errors_end_the_visit() -> None:
    h = Harness([tool(FAIL_WIRE, call_id=f"c{i}") for i in range(5)])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks(generic_gates("data_issue"))))
    assert (outcome.trigger, outcome.exited_by) == ("data_issue", "ConsecutiveErrorsGate")


def test_an_unlisted_tool_reaches_the_tool_gates_as_an_error() -> None:
    # Pydantic AI answers an unknown name itself; the runtime still runs it
    # through the gates, refuses it and counts it (review queue, 7.1 item 12).
    seen: list[tuple[str, str, bool | None]] = []

    class Watch(BaseGate):
        def before_tool(self, event: BeforeTool) -> GateDecision:
            seen.append(("before", event.call.name, None))
            return CONTINUE

        def after_tool(self, event: AfterTool) -> GateDecision:
            seen.append(("after", event.call.name, event.result.is_error))
            return CONTINUE

    h = Harness([tool("contract__nope", {"x": 1}), finish()])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks([Watch()])))
    assert outcome.trigger == "success"
    assert seen[:2] == [("before", "contract__nope", None), ("after", "contract__nope", True)]
    assert (outcome.stats.tool_errors, outcome.stats.tool_calls) == (1, 0)
    [event] = h.events
    assert (event.tool, event.is_error, event.call_id) == ("contract__nope", True, "c1")
    assert event.arguments_preview == '{"x": 1}'
    assert h.session.calls == []  # an unknown name never reaches the gateway


def test_unlisted_tools_end_the_visit_through_consecutive_errors() -> None:
    h = Harness([tool("contract__nope", call_id=f"c{i}") for i in range(5)])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks(generic_gates("data_issue"))))
    assert (outcome.trigger, outcome.exited_by) == ("data_issue", "ConsecutiveErrorsGate")
    assert outcome.stats.tool_errors == 5  # the gate's limit


def test_a_gate_exit_on_an_unlisted_tool_ends_the_visit() -> None:
    class Stop(BaseGate):
        def before_tool(self, event: BeforeTool) -> GateDecision:
            return Exit(trigger="data_issue", reason="no guessing")

    h = Harness([tool("contract__nope")])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks([Stop()])))
    assert (outcome.trigger, outcome.exited_by) == ("data_issue", "Stop")
    assert h.events == []


def test_silent_turns_are_reprompted_until_the_silence_gate_exits() -> None:
    h = Harness([say("hmm"), say("thinking"), say("still thinking")])
    outcome = run(h.runtime().run_phase(spec(), PhaseHooks(generic_gates("data_issue"))))
    assert (outcome.trigger, outcome.exited_by) == ("data_issue", "SilenceGate")
    assert outcome.stats.turns == 3


def test_a_failed_model_call_raises_a_model_error() -> None:
    def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status_code=529, model_name=MODEL, body={"type": "overloaded_error"})

    h = Harness([broken])
    with pytest.raises(PydanticAIModelError) as raised:
        run(h.runtime().run_phase(spec(), PhaseHooks()))
    assert raised.value.status == 529
    assert not isinstance(raised.value, ModelRequestRefused)


def test_a_refused_model_call_is_a_refusal() -> None:
    def refused(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(
            status_code=400, model_name=MODEL, body={"type": "invalid_request_error"}
        )

    with pytest.raises(PydanticAIModelRefused):
        run(Harness([refused]).runtime().run_phase(spec(), PhaseHooks()))


def test_a_model_the_catalog_cannot_price_is_refused_before_any_call() -> None:
    h = Harness([finish()])
    with pytest.raises(PydanticAIModelRefused, match="not in the model catalog"):
        run(h.runtime().run_phase(spec(model="claude-unknown"), PhaseHooks()))
    assert h.script.seen == []


def test_model_interceptors_wrap_every_request_outermost_first() -> None:
    order: list[str] = []

    def interceptor(label: str) -> Any:
        async def intercept(call: PortCall, proceed: CallNext) -> object:
            order.append(f"{label}:{call.port}.{call.method}")
            return await proceed()

        return intercept

    h = Harness([tool(ECHO_WIRE), finish()])
    run(
        h.runtime(model_interceptors=(interceptor("outer"), interceptor("inner"))).run_phase(
            spec(), PhaseHooks()
        )
    )
    assert order == ["outer:model.complete", "inner:model.complete"] * 2


# ----- budgets ----------------------------------------------------------------------


def test_a_spent_turn_budget_ends_the_visit_without_a_trigger() -> None:
    h = Harness([tool(ECHO_WIRE, call_id="c1"), tool(ECHO_WIRE, call_id="c2"), finish()])
    outcome = run(h.runtime().run_phase(spec(budgets=Budgets(turns=2)), PhaseHooks()))
    assert (outcome.trigger, outcome.exhausted) == (None, BudgetDimension.TURNS)
    assert len(h.script.seen) == 2
    assert outcome.stats.turns == 2


def test_a_spent_tool_call_budget_ends_the_visit_at_the_next_counted_call() -> None:
    h = Harness([tool(ECHO_WIRE, call_id="c1"), tool(ECHO_WIRE, call_id="c2"), finish()])
    outcome = run(h.runtime().run_phase(spec(budgets=Budgets(tool_calls=1)), PhaseHooks()))
    assert outcome.exhausted is BudgetDimension.TOOL_CALLS
    assert len(h.session.calls) == 1


def test_a_spent_tool_call_budget_still_lets_the_model_finish() -> None:
    h = Harness([tool(ECHO_WIRE), finish()])
    outcome = run(h.runtime().run_phase(spec(budgets=Budgets(tool_calls=1)), PhaseHooks()))
    assert outcome.trigger == "success"


def test_a_spent_cost_budget_ends_the_visit() -> None:
    # Each scripted turn costs 1000 x 0.10 + 100 x 0.50 per million = $0.00015.
    h = Harness([tool(ECHO_WIRE, call_id="c1"), tool(ECHO_WIRE, call_id="c2"), finish()])
    outcome = run(h.runtime().run_phase(spec(budgets=Budgets(cost_usd=0.0002)), PhaseHooks()))
    assert outcome.exhausted is BudgetDimension.COST
    assert outcome.stats.turns == 2
    assert outcome.cost.usd == Decimal("0.0003")


def test_a_passed_deadline_ends_the_visit_before_any_call() -> None:
    now = datetime(2026, 12, 27, tzinfo=UTC)
    h = Harness([finish()])
    s = spec(budgets=Budgets(deadline_seconds=1), deadline=now - timedelta(seconds=1))
    outcome = run(h.runtime(clock=lambda: now).run_phase(s, PhaseHooks()))
    assert outcome.exhausted is BudgetDimension.DEADLINE
    assert h.script.seen == []


def test_the_deadline_cuts_a_slow_visit_short() -> None:
    async def go() -> Any:
        class Slow(StubToolSession):
            async def call_tool(self, call: Any) -> ToolResult:
                await asyncio.sleep(5)
                return await super().call_tool(call)

        h = Harness([tool(ECHO_WIRE), finish()], Slow(results()))
        deadline = datetime.now(UTC) + timedelta(seconds=0.3)
        s = spec(budgets=Budgets(deadline_seconds=0.3), deadline=deadline)
        return await h.runtime().run_phase(s, PhaseHooks())

    outcome = run(go())
    assert outcome.exhausted is BudgetDimension.DEADLINE


def test_job_status_calls_are_not_counted() -> None:
    status = "contract/get_job_status"
    session = StubToolSession({**results(), status: ToolResult(text="done")})
    h = Harness([tool("contract__get_job_status"), finish()], session)
    outcome = run(h.runtime().run_phase(spec(budgets=Budgets(tool_calls=1)), PhaseHooks()))
    assert outcome.stats.tool_calls == 0
    assert QualifiedTool.parse(status).tool == "get_job_status"


def test_loading_the_adapter_turns_off_pydantic_ais_version_check() -> None:
    import os

    import pydantic_ai
    from pydantic_ai import _version_check

    assert os.environ["PYDANTIC_AI_NO_VERSION_CHECK"] == "1"
    assert not _version_check.version_check_enabled()
    assert pydantic_ai.BANNER_ENABLED is False


def test_the_spec_and_session_schemas_are_left_as_they_were() -> None:
    finish_schema = spec().finish_tool.input_schema
    nested: JsonObject = {
        "type": "object",
        "properties": {"opts": {"type": "object", "properties": {"k": {"type": "integer"}}}},
    }
    listed = ToolSpec(name=ECHO, input_schema=nested)
    s = spec()
    before = (s.finish_tool.model_dump_json(), listed.model_dump_json())
    h = Harness(
        [tool(ECHO_WIRE, {"opts": {"k": 1}}), finish()], StubToolSession(results(), specs=[listed])
    )
    run(h.runtime().run_phase(s, PhaseHooks()))
    assert (s.finish_tool.model_dump_json(), listed.model_dump_json()) == before
    assert finish_schema == spec().finish_tool.input_schema
