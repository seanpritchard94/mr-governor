"""The generic port decorators: timeout, circuit breaker, budget breaker, monitoring."""

import asyncio
from collections.abc import Coroutine, Iterator, Mapping, MutableMapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from governor_core.budget import BudgetDimension, BudgetExhaustedError, BudgetLedger, Spend
from governor_core.decorators import (
    MODEL_METER,
    TOOL_CALL_METER,
    BreakerState,
    BudgetBreaker,
    CircuitBreaker,
    CircuitOpenError,
    Monitoring,
    PortCall,
    PortTimeoutError,
    Timeout,
    counts_as_decision_failure,
    decorate,
)
from governor_core.decorators.monitoring import annotate_call_span
from governor_core.hooks import RuntimeCapability
from governor_core.lifecycle import Budgets
from governor_core.policy import QualifiedTool
from governor_core.ports.decisions import (
    Answer,
    DecisionInput,
    DecisionRequestError,
    DecisionUnavailableError,
    Probability,
    Question,
    QuestionKind,
)
from governor_core.ports.model import (
    ModelClient,
    ModelError,
    ModelRequest,
    ModelRequestRefused,
    ModelResponse,
    StopReason,
    StubModelClient,
)
from governor_core.ports.monitor import Span, SpanKind
from governor_core.ports.runtime import AgentRuntime, PhaseOutcome, StubAgentRuntime
from governor_core.ports.tools import StubToolSession, ToolAuthorizationError, ToolSession
from governor_core.telemetry import DecisionAttr
from governor_core.types import (
    Cost,
    JsonValue,
    Message,
    Role,
    Section,
    Source,
    ToolCall,
    ToolResult,
)


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def _request() -> ModelRequest:
    user = Message(role=Role.USER, content=(Section(text="hi", source=Source.INSTRUCTION),))
    return ModelRequest(model="m", messages=(user,), max_tokens=10)


def _reply(usd: str = "0") -> ModelResponse:
    return ModelResponse(
        message=Message(role=Role.ASSISTANT, content=(Section(text="ok", source=Source.MODEL),)),
        stop_reason=StopReason.END_TURN,
        model="m",
        cost=Cost(usd=Decimal(usd)),
    )


class _Flaky:
    """A model client whose next calls fail or succeed as scripted."""

    def __init__(self) -> None:
        self.fail_next = 0
        self.calls = 0
        self.version = "v1"

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        if self.fail_next:
            self.fail_next -= 1
            raise ModelError("upstream 503")
        return _reply()

    def describe(self) -> str:
        return "flaky"


def _state(breaker: CircuitBreaker) -> BreakerState:
    return breaker.state  # a call, so mypy does not narrow it between checks


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


# ----- decorate -------------------------------------------------------------------


def test_decorated_port_keeps_its_protocol_and_sync_members() -> None:
    inner = _Flaky()
    seen: list[str] = []

    async def spy(call: Any, proceed: Any) -> object:
        seen.append(f"{call.port}.{call.method}")
        return await proceed()

    client = decorate(inner, spy, port="model")
    assert isinstance(client, ModelClient)
    assert client.describe() == "flaky"
    assert client.version == "v1"
    run(client.complete(_request()))
    assert seen == ["model.complete"]


def test_decorators_stack_outermost_first() -> None:
    order: list[str] = []

    def tag(name: str) -> Any:
        async def interceptor(call: Any, proceed: Any) -> object:
            order.append(name)
            return await proceed()

        return interceptor

    client = decorate(decorate(_Flaky(), tag("inner"), port="model"), tag("outer"), port="model")
    run(client.complete(_request()))
    assert order == ["outer", "inner"]


def test_methods_limits_what_is_intercepted() -> None:
    seen: list[str] = []

    async def spy(call: Any, proceed: Any) -> object:
        seen.append(call.method)
        return await proceed()

    session = decorate(
        StubToolSession({"t/a": ToolResult()}), spy, port="tool_session", methods={"call_tool"}
    )
    run(session.list_tools())
    run(session.call_tool(ToolCall(id="1", name="t/a")))
    assert seen == ["call_tool"]


# ----- Timeout --------------------------------------------------------------------


class _Slow:
    async def complete(self, request: ModelRequest) -> ModelResponse:
        await asyncio.sleep(10)
        return _reply()


def test_timeout_cancels_a_slow_call() -> None:
    client = decorate(_Slow(), Timeout(0.01), port="model")
    with pytest.raises(PortTimeoutError) as raised:
        run(client.complete(_request()))
    assert (raised.value.call.port, raised.value.call.method) == ("model", "complete")


def test_timeout_passes_a_fast_call_and_its_errors() -> None:
    inner = _Flaky()
    client = decorate(inner, Timeout(5), port="model")
    assert run(client.complete(_request())).model == "m"
    inner.fail_next = 1
    with pytest.raises(ModelError):
        run(client.complete(_request()))


def test_timeout_must_be_positive() -> None:
    with pytest.raises(ValueError):
        Timeout(0)


# ----- Circuit breaker -------------------------------------------------------------


def test_breaker_opens_after_consecutive_failures_and_refuses_without_calling() -> None:
    clock, inner = _Clock(), _Flaky()
    breaker = CircuitBreaker(failure_threshold=2, reset_after=30, clock=clock)
    client = decorate(inner, breaker, port="model")
    inner.fail_next = 2
    for _ in range(2):
        with pytest.raises(ModelError):
            run(client.complete(_request()))
    assert _state(breaker) is BreakerState.OPEN
    with pytest.raises(CircuitOpenError):
        run(client.complete(_request()))
    assert inner.calls == 2


def test_a_success_resets_the_failure_count() -> None:
    inner = _Flaky()
    breaker = CircuitBreaker(failure_threshold=2, reset_after=30, clock=_Clock())
    client = decorate(inner, breaker, port="model")
    inner.fail_next = 1
    with pytest.raises(ModelError):
        run(client.complete(_request()))
    run(client.complete(_request()))
    inner.fail_next = 1
    with pytest.raises(ModelError):
        run(client.complete(_request()))
    assert _state(breaker) is BreakerState.CLOSED


def test_half_open_trial_closes_on_success_and_reopens_on_failure() -> None:
    clock, inner = _Clock(), _Flaky()
    breaker = CircuitBreaker(failure_threshold=1, reset_after=30, clock=clock)
    client = decorate(inner, breaker, port="model")
    inner.fail_next = 1
    with pytest.raises(ModelError):
        run(client.complete(_request()))
    clock.now = 30
    assert _state(breaker) is BreakerState.HALF_OPEN
    inner.fail_next = 1
    with pytest.raises(ModelError):
        run(client.complete(_request()))
    assert _state(breaker) is BreakerState.OPEN
    clock.now = 60
    run(client.complete(_request()))
    assert _state(breaker) is BreakerState.CLOSED


def test_half_open_lets_only_one_trial_through() -> None:
    clock = _Clock()
    breaker = CircuitBreaker(failure_threshold=1, reset_after=1, clock=clock)
    release = asyncio.Event()

    class _Gated:
        fail = True

        async def complete(self, request: ModelRequest) -> ModelResponse:
            if self.fail:
                self.fail = False
                raise ModelError("down")
            await release.wait()
            return _reply()

    client = decorate(_Gated(), breaker, port="model")

    async def scenario() -> None:
        with pytest.raises(ModelError):
            await client.complete(_request())
        clock.now = 1
        trial = asyncio.create_task(client.complete(_request()))
        await asyncio.sleep(0)
        with pytest.raises(CircuitOpenError):
            await client.complete(_request())
        release.set()
        await trial

    run(scenario())
    assert _state(breaker) is BreakerState.CLOSED


def test_denials_do_not_trip_the_breaker() -> None:
    breaker = CircuitBreaker(failure_threshold=1, reset_after=30, clock=_Clock())
    session = decorate(StubToolSession({}), breaker, port="tool_session")
    for _ in range(3):
        with pytest.raises(ToolAuthorizationError):
            run(session.call_tool(ToolCall(id="1", name="t/a")))
    assert _state(breaker) is BreakerState.CLOSED


# ----- Budget breaker --------------------------------------------------------------


def test_budget_breaker_refuses_once_tool_calls_are_spent() -> None:
    ledger = BudgetLedger(Budgets(tool_calls=2))
    inner = StubToolSession({"t/a": ToolResult()})
    session: ToolSession = decorate(
        inner, BudgetBreaker(ledger, TOOL_CALL_METER), port="tool_session"
    )
    run(session.list_tools())
    for i in range(2):
        run(session.call_tool(ToolCall(id=str(i), name="t/a")))
    with pytest.raises(BudgetExhaustedError) as raised:
        run(session.call_tool(ToolCall(id="3", name="t/a")))
    assert raised.value.dimension is BudgetDimension.TOOL_CALLS
    assert len(inner.calls) == 2


def test_budget_breaker_charges_model_turns_and_cost() -> None:
    ledger = BudgetLedger(Budgets(cost_usd=0.05, turns=10))
    client = decorate(
        StubModelClient([_reply("0.03"), _reply("0.03"), _reply("0.03")]),
        BudgetBreaker(ledger, MODEL_METER),
        port="model",
    )
    run(client.complete(_request()))
    run(client.complete(_request()))
    assert ledger.spent == Spend(turns=2, cost_usd=Decimal("0.06"))
    with pytest.raises(BudgetExhaustedError) as raised:
        run(client.complete(_request()))
    assert raised.value.dimension is BudgetDimension.COST


def test_budget_breaker_does_not_charge_a_failed_call() -> None:
    ledger = BudgetLedger(Budgets(turns=1))
    inner = _Flaky()
    inner.fail_next = 1
    client = decorate(inner, BudgetBreaker(ledger, MODEL_METER), port="model")
    with pytest.raises(ModelError):
        run(client.complete(_request()))
    run(client.complete(_request()))
    assert ledger.spent.turns == 1


def test_budget_ledger_deadline_from_seconds_uses_the_clock() -> None:
    now = [datetime(2026, 12, 27, tzinfo=UTC)]
    ledger = BudgetLedger(Budgets(deadline_seconds=60), clock=lambda: now[0])
    assert ledger.exhausted() is None
    now[0] += timedelta(seconds=60)
    assert ledger.exhausted() is BudgetDimension.DEADLINE


def test_an_explicit_deadline_wins() -> None:
    start = datetime(2026, 12, 27, tzinfo=UTC)
    ledger = BudgetLedger(Budgets(deadline_seconds=600), deadline=start, clock=lambda: start)
    assert ledger.exhausted() is BudgetDimension.DEADLINE


def test_one_ledger_shared_by_model_and_tools() -> None:
    ledger = BudgetLedger(Budgets(turns=1, tool_calls=5))
    client = decorate(
        StubModelClient([_reply(), _reply()]), BudgetBreaker(ledger, MODEL_METER), port="model"
    )
    session = decorate(
        StubToolSession({"t/a": ToolResult()}),
        BudgetBreaker(ledger, TOOL_CALL_METER),
        port="tool_session",
    )
    run(client.complete(_request()))
    with pytest.raises(BudgetExhaustedError):
        run(session.call_tool(ToolCall(id="1", name="t/a")))


# ----- Monitoring ------------------------------------------------------------------


class _RecordingSpan:
    def __init__(self, name: str) -> None:
        self.name = name
        self.errors: list[BaseException | str] = []
        self.model_calls: list[tuple[ModelRequest, ModelResponse]] = []
        self.attributes: dict[str, JsonValue] = {}
        self.input: JsonValue = None
        self.output: JsonValue = None

    def set_input(self, value: JsonValue) -> None:
        self.input = value

    def set_output(self, value: JsonValue) -> None:
        self.output = value

    def set_attributes(self, attributes: Mapping[str, JsonValue]) -> None:
        self.attributes.update(attributes)

    def record_model_call(self, request: ModelRequest, response: ModelResponse) -> None:
        self.model_calls.append((request, response))

    def record_error(self, error: BaseException | str) -> None:
        self.errors.append(error)

    def add_event(self, name: str, attributes: Mapping[str, JsonValue]) -> None:
        pass


class _RecordingMonitor:
    def __init__(self) -> None:
        self.spans: list[tuple[_RecordingSpan, SpanKind]] = []

    def span(
        self, name: str, kind: SpanKind, *, attributes: Mapping[str, JsonValue] | None = None
    ) -> AbstractContextManager[Span]:
        span = _RecordingSpan(name)
        span.set_attributes(attributes or {})
        self.spans.append((span, kind))
        return self._open(span)

    @contextmanager
    def _open(self, span: _RecordingSpan) -> Iterator[Span]:
        yield span

    def inject(self, carrier: MutableMapping[str, str]) -> None:
        pass

    def attach(self, carrier: Mapping[str, str]) -> AbstractContextManager[None]:
        return nullcontext()

    def shutdown(self) -> None:
        pass


def test_monitoring_opens_a_span_per_call_and_records_model_calls() -> None:
    monitor = _RecordingMonitor()
    client = decorate(StubModelClient([_reply()]), Monitoring(monitor, SpanKind.LLM), port="model")
    request = _request()
    response = run(client.complete(request))
    [(span, kind)] = monitor.spans
    assert (span.name, kind) == ("model.complete", SpanKind.LLM)
    assert span.attributes == {"governor.port": "model", "governor.method": "complete"}
    assert span.model_calls == [(request, response)]


def test_monitoring_records_an_error_and_lets_it_propagate() -> None:
    monitor = _RecordingMonitor()
    session = decorate(StubToolSession({}), Monitoring(monitor, SpanKind.TOOL), port="tool_session")
    with pytest.raises(ToolAuthorizationError):
        run(session.call_tool(ToolCall(id="1", name="t/a")))
    [(span, _)] = monitor.spans
    assert isinstance(span.errors[0], ToolAuthorizationError)
    assert span.errors[0].tool == QualifiedTool.parse("t/a")


def test_monitoring_names_tool_spans_by_the_span_contract() -> None:
    monitor = _RecordingMonitor()
    results = {"ds-tools/fit": ToolResult(text="Error: bad column", is_error=True)}
    session = decorate(
        StubToolSession(results), Monitoring(monitor, SpanKind.TOOL), port="tool_session"
    )
    result = run(session.call_tool(ToolCall(id="1", name="ds-tools/fit")))
    assert result.is_error
    [(span, kind)] = monitor.spans
    assert (span.name, kind) == ("fit", SpanKind.TOOL)
    assert span.attributes["governor.tool.target"] == "ds-tools"
    assert span.attributes["governor.tool.qualified_name"] == "ds-tools/fit"
    assert span.attributes["governor.tool.is_error"] is True
    assert span.errors == ["Error: bad column"]


def test_monitoring_names_a_tool_span_passed_by_keyword() -> None:
    monitor = _RecordingMonitor()
    session = decorate(
        StubToolSession({"ds-tools/fit": ToolResult(text="ok")}),
        Monitoring(monitor, SpanKind.TOOL),
        port="tool_session",
    )
    run(session.call_tool(call=ToolCall(id="1", name="ds-tools/fit")))
    [(span, _)] = monitor.spans
    assert span.name == "fit"
    assert span.attributes["governor.tool.target"] == "ds-tools"
    assert span.attributes["governor.tool.is_error"] is False


def test_a_decorated_runtime_keeps_its_capabilities_property() -> None:
    runtime = StubAgentRuntime(
        PhaseOutcome(trigger="success"), capabilities=frozenset({RuntimeCapability.INJECT})
    )
    wrapped = decorate(runtime, Timeout(5), port="agent_runtime")
    assert isinstance(wrapped, AgentRuntime)
    assert wrapped.capabilities == {RuntimeCapability.INJECT}


class _OwnTimeout:
    async def complete(self, request: ModelRequest) -> ModelResponse:
        raise TimeoutError("http read timeout")


def test_timeout_keeps_the_calls_own_timeout_error() -> None:
    client = decorate(_OwnTimeout(), Timeout(5), port="model")
    with pytest.raises(TimeoutError) as raised:
        run(client.complete(_request()))
    assert not isinstance(raised.value, PortTimeoutError)


def test_parallel_tool_calls_cannot_all_pass_one_budget_check() -> None:
    ledger = BudgetLedger(Budgets(tool_calls=2))
    started: list[str] = []
    release = asyncio.Event()

    class _Waiting:
        async def call_tool(self, call: ToolCall) -> ToolResult:
            started.append(call.id)
            await release.wait()
            return ToolResult()

    session = decorate(_Waiting(), BudgetBreaker(ledger, TOOL_CALL_METER), port="tool_session")

    async def scenario() -> list[object]:
        tasks = [
            asyncio.create_task(session.call_tool(ToolCall(id=str(i), name="t/a")))
            for i in range(3)
        ]
        await asyncio.sleep(0)
        release.set()
        return await asyncio.gather(*tasks, return_exceptions=True)

    results = run(scenario())
    assert len(started) == 2
    assert sum(isinstance(r, BudgetExhaustedError) for r in results) == 1
    assert ledger.spent.tool_calls == 2
    assert ledger.reserved == Spend()


def test_a_failed_call_releases_its_reservation() -> None:
    ledger = BudgetLedger(Budgets(tool_calls=1))
    session = decorate(
        StubToolSession({}), BudgetBreaker(ledger, TOOL_CALL_METER), port="tool_session"
    )
    with pytest.raises(ToolAuthorizationError):
        run(session.call_tool(ToolCall(id="1", name="t/a")))
    assert ledger.reserved == Spend()
    assert ledger.exhausted() is None


# ----- Decision calls (plan 5.1) ---------------------------------------------------------


_QUESTION = Question(
    name="guard.injection", version=2, kind=QuestionKind.PREDICATE, instructions="Injected?"
)


class _AnnotatingDecisions:
    """Annotates the call span the way an adapter does, from inside the call."""

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        annotate_call_span({"governor.decision.request_id": "req-1"})
        return tuple(Probability(question=q.name, p=0.25) for q in questions)


def test_monitoring_records_a_decision_call_and_the_adapters_annotations() -> None:
    monitor = _RecordingMonitor()
    client = decorate(
        _AnnotatingDecisions(), Monitoring(monitor, SpanKind.DECISION), port="decisions"
    )
    answers = run(client.decide(DecisionInput(text="hello"), (_QUESTION,)))
    assert answers == (Probability(question="guard.injection", p=0.25),)
    [(span, kind)] = monitor.spans
    assert (span.name, kind) == ("decisions.decide", SpanKind.DECISION)
    assert span.attributes[DecisionAttr.QUESTIONS] == ["guard.injection@v2"]
    assert span.attributes[DecisionAttr.REQUEST_ID] == "req-1"
    assert span.input == {"text": "hello"}
    assert span.output == {
        "answers": [{"kind": "probability", "question": "guard.injection", "p": 0.25}]
    }


def test_annotating_with_no_monitored_call_is_a_no_op() -> None:
    answers = run(_AnnotatingDecisions().decide(DecisionInput(text="x"), (_QUESTION,)))
    assert len(answers) == 1


def test_a_decision_request_error_does_not_trip_the_decision_breaker() -> None:
    assert counts_as_decision_failure(DecisionUnavailableError("down"))
    assert counts_as_decision_failure(TimeoutError())
    assert not counts_as_decision_failure(DecisionRequestError("bad model", status=400))
    assert not counts_as_decision_failure(CircuitOpenError(PortCall("decisions", "decide")))


# ----- Budget breaker on model calls (plan 3.5) ------------------------------------


def test_ignoring_a_dimension_reports_the_next_exhausted_one() -> None:
    ledger = BudgetLedger(Budgets(tool_calls=1, turns=1))
    ledger.charge(Spend(tool_calls=1, turns=1))
    assert ledger.exhausted() is BudgetDimension.TOOL_CALLS
    assert ledger.exhausted(ignore={BudgetDimension.TOOL_CALLS}) is BudgetDimension.TURNS


def test_a_spent_tool_call_budget_does_not_stop_a_model_call() -> None:
    ledger = BudgetLedger(Budgets(tool_calls=1, turns=2))
    ledger.charge(Spend(tool_calls=1))
    client = decorate(
        StubModelClient([_reply(), _reply()]), BudgetBreaker(ledger, MODEL_METER), port="model"
    )
    run(client.complete(_request()))
    run(client.complete(_request()))
    with pytest.raises(BudgetExhaustedError) as raised:
        run(client.complete(_request()))
    assert raised.value.dimension is BudgetDimension.TURNS


class _Overlapping:
    """A model client that records how many calls overlap, each costing ``usd``."""

    def __init__(self, usd: str) -> None:
        self.usd = usd
        self.running = 0
        self.most_at_once = 0
        self.calls = 0

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        await asyncio.sleep(0.01)
        self.running -= 1
        return _reply(self.usd)


def _parallel(client: ModelClient, n: int) -> list[object]:
    async def scenario() -> list[object]:
        calls = [client.complete(_request()) for _ in range(n)]
        return await asyncio.gather(*calls, return_exceptions=True)

    return run(scenario())


def test_parallel_model_calls_overshoot_a_cost_budget_by_one_call_at_most() -> None:
    # Each call costs 0.04 against a 0.10 budget: three calls reach it (0.12),
    # one call past it at most, and the other three are refused.
    ledger = BudgetLedger(Budgets(cost_usd=0.10))
    inner = _Overlapping("0.04")
    client = decorate(inner, BudgetBreaker(ledger, MODEL_METER), port="model")
    results = _parallel(client, 6)
    assert inner.most_at_once == 1
    assert inner.calls == 3
    assert ledger.spent.cost_usd == Decimal("0.12")
    refused = [r for r in results if isinstance(r, BudgetExhaustedError)]
    assert len(refused) == 3 and all(r.dimension is BudgetDimension.COST for r in refused)
    assert ledger.reserved == Spend()


def test_one_model_call_at_a_time_holds_across_breakers_on_one_ledger() -> None:
    ledger = BudgetLedger(Budgets(cost_usd=1.0))
    inner = _Overlapping("0.01")
    first = decorate(inner, BudgetBreaker(ledger, MODEL_METER), port="model")
    second = decorate(inner, BudgetBreaker(ledger, MODEL_METER), port="model")

    async def scenario() -> None:
        await asyncio.gather(first.complete(_request()), second.complete(_request()))

    run(scenario())
    assert inner.most_at_once == 1


def test_model_calls_without_a_cost_limit_run_in_parallel() -> None:
    ledger = BudgetLedger(Budgets(turns=10))
    inner = _Overlapping("0.04")
    client = decorate(inner, BudgetBreaker(ledger, MODEL_METER), port="model")
    _parallel(client, 3)
    assert inner.most_at_once == 3
    assert ledger.spent.turns == 3


def test_a_cancelled_model_call_frees_the_next_one() -> None:
    ledger = BudgetLedger(Budgets(cost_usd=1.0))
    inner = _Overlapping("0.01")
    client = decorate(inner, BudgetBreaker(ledger, MODEL_METER), port="model")

    async def scenario() -> None:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.001):
                await client.complete(_request())
        await client.complete(_request())

    run(scenario())
    assert ledger.spent.turns == 1
    assert ledger.reserved == Spend()


def test_a_timeout_inside_the_breaker_counts_as_a_failure() -> None:
    class _Hangs:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            await asyncio.sleep(10)
            raise AssertionError("not reached")

    breaker = CircuitBreaker(failure_threshold=1, reset_after=30)
    client = decorate(decorate(_Hangs(), Timeout(0.01), port="model"), breaker, port="model")
    with pytest.raises(PortTimeoutError):
        run(client.complete(_request()))
    assert _state(breaker) is BreakerState.OPEN


def test_a_refused_model_request_does_not_trip_the_breaker() -> None:
    class _Refuses:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            raise ModelRequestRefused("HTTP 400: prompt is too long")

    breaker = CircuitBreaker(failure_threshold=1, reset_after=30)
    client = decorate(_Refuses(), breaker, port="model")
    for _ in range(3):
        with pytest.raises(ModelRequestRefused):
            run(client.complete(_request()))
    assert _state(breaker) is BreakerState.CLOSED
