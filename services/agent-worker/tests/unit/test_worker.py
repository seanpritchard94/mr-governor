"""The phase-run API end to end: the worker drives a scripted model through a real
MCP session on the testkit's HTTP gateway, and streams the visit's events."""

import asyncio
import json
import socket
from collections.abc import Iterator
from contextlib import AbstractAsyncContextManager
from datetime import timedelta

import httpx2
import pytest
from pydantic import HttpUrl, SecretStr

from governor_agent_worker.app import PhaseRunService, create_app
from governor_agent_worker.settings import AgentWorkerSettings, ModelResilience
from governor_agent_worker.wiring import (
    VisitWiring,
    build_app,
    reference_runtime,
    resilient_model,
    wire,
)
from governor_core.composition import compose
from governor_core.events import ToolCalled
from governor_core.hooks import BaseGate, Exit, GateDecision, RuntimeCapability
from governor_core.hooks import BeforeTool as BeforeToolEvent
from governor_core.lifecycle import parse_lifecycle
from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.phase_runs import (
    PHASE_RUN_EVENT,
    PhaseRunAccepted,
    PhaseRunEnded,
    PhaseRunEvent,
    PhaseRunFailed,
    PhaseRunState,
    PhaseRunStatus,
)
from governor_core.policy import PolicyModel, Role, RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.ports.credentials import TokenRequest
from governor_core.ports.domain import StubDomainPack
from governor_core.ports.model import ModelClient, ModelRequest, ModelResponse
from governor_core.ports.monitor import SpanKind
from governor_core.ports.runtime import PhaseSpec
from governor_core.ports.tools import ToolSession
from governor_core.types.directives import BacktrackDirective
from governor_core.types.messages import Message, Section, Source
from governor_core.types.messages import Role as MessageRole
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS
from governor_llm_anthropic.client import AnthropicMessagesClient
from governor_runtime.finish import finish_tool_spec
from governor_runtime.mcp_session import open_mcp_session
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.gateway.http import HttpGateway, serve_http_gateway
from governor_testkit.mock_llm import (
    MockCall,
    MockError,
    MockLlm,
    MockScript,
    MockTurn,
    serve_provider,
)
from governor_testkit.monitor import InMemoryMonitor, RecordedSpan
from governor_testkit.sample_server import SAMPLE_TARGET, sample_server
from governor_testkit.scripted_llm import ScriptedModelClient, call, finish, say

RUN = "run-w"
ROLE = "contract.agent"
ECHO = QualifiedTool.parse(f"{SAMPLE_TARGET}/echo")
TRIGGERS = ("success", "data_issue")


@pytest.fixture(scope="module")
def served() -> Iterator[tuple[str, FakeCredentialIssuer]]:
    issuer = FakeCredentialIssuer()
    role = Role(name=ROLE, kind=RoleKind.AGENT, tools=frozenset({ECHO}))
    gateway = HttpGateway(PolicyModel(roles={ROLE: role}, catalog=frozenset({ECHO})), issuer)
    gateway.mount(SAMPLE_TARGET, sample_server(), run_id=RUN)
    with serve_http_gateway(gateway) as base:
        yield base, issuer


def _spec(served: tuple[str, FakeCredentialIssuer], *, phase: str = "Work") -> PhaseSpec:
    base, issuer = served
    request = TokenRequest(
        sub=f"{RUN}-visit",
        run_id=RUN,
        role=ROLE,
        audience=("mcp-gateway",),
        ttl=timedelta(hours=1),
    )
    token = asyncio.run(issuer.mint(request)).token
    return PhaseSpec(
        run_id=RUN,
        phase=phase,
        visit=0,
        system=(Section(text="Work the data.", source=Source.INSTRUCTION, key="frame"),),
        mcp_url=HttpUrl(f"{base}/runs/{RUN}/mcp"),
        token=SecretStr(token.get_secret_value()),
        model_tier="standard",
        model="test-model",
        triggers=TRIGGERS,
        finish_tool=finish_tool_spec(TRIGGERS),
    )


def _open(spec: PhaseSpec) -> AbstractAsyncContextManager[ToolSession]:
    return open_mcp_session(str(spec.mcp_url), spec.token, denials=AGENTGATEWAY_DENIALS)


def _wiring(model: ModelClient, domain: StubDomainPack | None = None) -> VisitWiring:
    return VisitWiring(reference_runtime(model), domain, open_session=_open)


def _events(body: str) -> list[PhaseRunEvent]:
    events: list[PhaseRunEvent] = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(PHASE_RUN_EVENT.validate_json(line.removeprefix("data: ")))
    return events


async def _visit(
    app: object, spec: PhaseSpec
) -> tuple[PhaseRunAccepted, list[PhaseRunEvent], PhaseRunStatus]:
    transport = httpx2.ASGITransport(app=app)  # type: ignore[arg-type]  # a Starlette app
    async with httpx2.AsyncClient(transport=transport, base_url="http://worker") as client:
        started = await client.post("/phase-runs", content=spec.to_wire())
        assert started.status_code == 201, started.text
        accepted = PhaseRunAccepted.model_validate_json(started.content)
        assert started.headers["location"] == f"/phase-runs/{accepted.id}"
        streamed = await client.get(accepted.events)
        assert streamed.headers["content-type"].startswith("text/event-stream")
        status = await client.get(f"/phase-runs/{accepted.id}")
        return accepted, _events(streamed.text), PhaseRunStatus.model_validate_json(status.content)


def test_a_visit_streams_tool_calls_then_its_outcome(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    model = ScriptedModelClient([call(str(ECHO), {"text": "hi"}), finish("success")])
    app = build_app(_wiring(model))
    _, events, status = asyncio.run(_visit(app, _spec(served)))

    assert [type(e) for e in events] == [ToolCalled, PhaseRunEnded]
    called = events[0]
    assert isinstance(called, ToolCalled) and called.tool == str(ECHO) and not called.is_error
    ended = events[-1]
    assert isinstance(ended, PhaseRunEnded) and ended.outcome.trigger == "success"
    assert status.state is PhaseRunState.ENDED and status.outcome == ended.outcome
    model.assert_exhausted()


def test_every_tool_call_gets_a_tool_span(served: tuple[str, FakeCredentialIssuer]) -> None:
    model = ScriptedModelClient([call(str(ECHO), {"text": "hi"}), finish("success")])
    monitor = InMemoryMonitor()
    app = build_app(
        VisitWiring(reference_runtime(model), None, open_session=_open, monitor=monitor)
    )
    asyncio.run(_visit(app, _spec(served)))

    # Named by the span contract: the bare tool, its target as an attribute.
    [span] = monitor.by_kind(SpanKind.TOOL)
    assert span.name == ECHO.tool
    assert span.attributes["governor.tool.target"] == SAMPLE_TARGET
    assert span.attributes["governor.tool.qualified_name"] == str(ECHO)
    assert span.attributes["governor.tool.is_error"] is False
    assert span.input == {"text": "hi"}
    # The visit it belongs to, so it can be filtered by run and phase too.
    assert span.attributes["governor.workflow_id"] == RUN
    assert span.attributes["governor.phase"] == "Work"
    assert span.attributes["governor.phase.visit"] == 0
    assert span.ended


def test_a_visits_spans_nest_under_the_engines_phase_span(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    # The engine injects its phase span into the spec (plan 3.4); the worker
    # attaches it around the visit, so every model and tool span continues it.
    engine = InMemoryMonitor()
    carrier: dict[str, str] = {}
    with engine.span("phase.Work", SpanKind.PHASE) as phase:
        engine.inject(carrier)
    model = ScriptedModelClient([call(str(ECHO), {"text": "hi"}), finish("success")])
    worker = InMemoryMonitor()
    app = build_app(
        VisitWiring(
            reference_runtime(model, monitor=worker), None, open_session=_open, monitor=worker
        )
    )
    spec = _spec(served).model_copy(update={"span_context": carrier})
    asyncio.run(_visit(app, spec))

    [tool] = worker.by_kind(SpanKind.TOOL)
    llm = worker.by_kind(SpanKind.LLM)
    assert len(llm) == 2, "one LLM span per model call"
    assert llm[0].model_calls, "the call is recorded for evaluators"
    for span in (tool, *llm):
        assert isinstance(phase, RecordedSpan)
        assert span.attributes["governor.workflow_id"] == RUN
        assert span.trace_id == phase.trace_id
        assert span.remote_parent_id == phase.span_id


def test_a_visit_without_span_context_starts_its_own_trace(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    model = ScriptedModelClient([call(str(ECHO), {"text": "hi"}), finish("success")])
    worker = InMemoryMonitor()
    app = build_app(
        VisitWiring(
            reference_runtime(model, monitor=worker), None, open_session=_open, monitor=worker
        )
    )
    asyncio.run(_visit(app, _spec(served)))
    assert worker.spans and all(s.remote_parent_id is None for s in worker.spans)


def test_the_worker_flushes_its_monitor_on_shutdown() -> None:
    monitor = InMemoryMonitor()
    app = build_app(
        VisitWiring(
            reference_runtime(ScriptedModelClient([])), None, open_session=_open, monitor=monitor
        )
    )

    async def cycle() -> None:
        async with app.router.lifespan_context(app):
            assert not monitor.shut_down

    asyncio.run(cycle())
    assert monitor.shut_down


def test_the_token_never_appears_in_events_or_status(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    spec = _spec(served)
    model = ScriptedModelClient([finish("success")])
    _, events, status = asyncio.run(_visit(build_app(_wiring(model)), spec))
    secret = spec.token.get_secret_value()
    assert all(secret not in e.model_dump_json() for e in events)
    assert secret not in status.model_dump_json()


def test_a_silent_model_is_exited_by_the_core_gates(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    model = ScriptedModelClient([say("hmm"), say("hmm"), say("hmm")])
    _, events, _ = asyncio.run(_visit(build_app(_wiring(model)), _spec(served)))
    ended = events[-1]
    assert isinstance(ended, PhaseRunEnded)
    assert ended.outcome.trigger == "data_issue" and ended.outcome.exited_by == "SilenceGate"


class _StopOnEcho(BaseGate):
    """A domain gate: ends the visit the first time echo is called."""

    emits = frozenset({RuntimeCapability.FORCED_EXIT})

    def before_tool(self, event: BeforeToolEvent) -> GateDecision:
        return Exit(trigger="data_issue", reason="echo is enough")


def _lifecycle() -> LifecycleSchema:
    return parse_lifecycle(
        """
domain: test
initial_phase: Work
model_tiers: [standard]
default_model_tier: standard
roles:
  test.agent: { tools: [contract/echo] }
phases:
  - id: Work
    role: test.agent
    prompt: p
    transitions: [{ "on": success, target: Done }, { "on": data_issue, target: Work }]
  - { id: Done, role: test.agent, prompt: p, transitions: [{ "on": success }] }
"""
    )


def test_domain_gates_run_after_the_core_gates(served: tuple[str, FakeCredentialIssuer]) -> None:
    domain = StubDomainPack(_lifecycle(), gates=(_StopOnEcho(),))
    model = ScriptedModelClient([call(str(ECHO), {"text": "hi"})])
    _, events, _ = asyncio.run(_visit(build_app(_wiring(model, domain)), _spec(served)))
    ended = events[-1]
    assert isinstance(ended, PhaseRunEnded) and ended.outcome.trigger == "data_issue"
    assert ended.outcome.exited_by == "_StopOnEcho"


def _rejected_finish_spec(served: tuple[str, FakeCredentialIssuer]) -> PhaseSpec:
    triggers = ("success", "data_issue", "another_pass")
    unreachable = QualifiedTool.parse("cleaning/replace_values")
    return _spec(served).model_copy(
        update={
            "triggers": triggers,
            "finish_tool": finish_tool_spec(triggers),
            "directive": BacktrackDirective(required_tools=frozenset({unreachable})),
        }
    )


@pytest.mark.parametrize(
    ("chosen", "trigger"),
    [("", "data_issue"), ("rejected_finish_triggers: [another_pass]\n", "another_pass")],
)
def test_rejected_finishes_end_the_visit_with_the_domains_trigger(
    served: tuple[str, FakeCredentialIssuer], chosen: str, trigger: str
) -> None:
    # Record 0027: the worker's core gates end a visit whose finish calls keep
    # being rejected, with the trigger the domain chose, else the stuck one.
    lifecycle = parse_lifecycle(
        f"""
domain: test
initial_phase: Work
model_tiers: [standard]
default_model_tier: standard
budget_exhausted_triggers: [data_issue]
{chosen}roles:
  test.agent: {{ tools: [contract/echo] }}
phases:
  - id: Work
    role: test.agent
    prompt: p
    transitions:
      - {{ "on": success }}
      - {{ "on": data_issue, target: Work }}
      - {{ "on": another_pass, target: Work }}
"""
    )
    model = ScriptedModelClient([finish("success")] * 4)
    app = build_app(_wiring(model, StubDomainPack(lifecycle)))
    _, events, _ = asyncio.run(_visit(app, _rejected_finish_spec(served)))
    ended = events[-1]
    assert isinstance(ended, PhaseRunEnded)
    assert ended.outcome.trigger == trigger
    assert ended.outcome.exited_by == "RejectedFinishGate"
    assert model.remaining == 1


def test_an_unknown_phase_is_refused(served: tuple[str, FakeCredentialIssuer]) -> None:
    app = build_app(_wiring(ScriptedModelClient([]), StubDomainPack(_lifecycle())))
    spec = _spec(served, phase="Nope")

    async def go() -> httpx2.Response:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://worker") as client:
            return await client.post("/phase-runs", content=spec.to_wire())

    response = asyncio.run(go())
    assert response.status_code == 422 and "Nope" in response.text


def test_an_invalid_spec_is_refused_without_echoing_it() -> None:
    app = build_app(_wiring(ScriptedModelClient([])))

    async def go() -> httpx2.Response:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://worker") as client:
            return await client.post("/phase-runs", json={"token": "sekrit", "phase": ""})

    response = asyncio.run(go())
    assert response.status_code == 422
    assert "sekrit" not in response.text


def test_a_model_error_fails_the_visit(served: tuple[str, FakeCredentialIssuer]) -> None:
    model = ScriptedModelClient([])  # an exhausted script raises on the first call
    _, events, status = asyncio.run(_visit(build_app(_wiring(model)), _spec(served)))
    failed = events[-1]
    assert isinstance(failed, PhaseRunFailed)
    assert status.state is PhaseRunState.FAILED


def test_a_visit_can_be_cancelled(served: tuple[str, FakeCredentialIssuer]) -> None:
    started = asyncio.Event()

    class _Hang:
        async def complete(self, request: object) -> object:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    app = build_app(_wiring(_Hang()))  # type: ignore[arg-type]  # a model that never answers
    spec = _spec(served)

    async def go() -> tuple[PhaseRunStatus, list[PhaseRunEvent]]:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://worker") as client:
            accepted = PhaseRunAccepted.model_validate_json(
                (await client.post("/phase-runs", content=spec.to_wire())).content
            )
            await started.wait()
            cancelled = await client.delete(f"/phase-runs/{accepted.id}")
            streamed = await client.get(accepted.events)
            return PhaseRunStatus.model_validate_json(cancelled.content), _events(streamed.text)

    status, events = asyncio.run(go())
    assert status.state is PhaseRunState.CANCELLED
    assert [e.kind for e in events] == ["phase_run_cancelled"]


def test_the_same_visit_cannot_run_twice(served: tuple[str, FakeCredentialIssuer]) -> None:
    class _Hang:
        async def complete(self, request: object) -> object:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    service = PhaseRunService(_wiring(_Hang()).runtime, _wiring(_Hang()).hooks)  # type: ignore[arg-type]
    app = create_app(service)
    spec = _spec(served)

    async def go() -> int:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://worker") as client:
            await client.post("/phase-runs", content=spec.to_wire())
            second = await client.post("/phase-runs", content=spec.to_wire())
            await service.shutdown()
            return second.status_code

    assert asyncio.run(go()) == 409


def test_unknown_runs_are_not_found_and_health_answers() -> None:
    app = build_app(_wiring(ScriptedModelClient([])))

    async def go() -> list[int]:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://worker") as client:
            return [
                (await client.get("/healthz")).status_code,
                (await client.get("/phase-runs/nope")).status_code,
                (await client.get("/phase-runs/nope/events")).status_code,
                (await client.delete("/phase-runs/nope")).status_code,
            ]

    assert asyncio.run(go()) == [200, 404, 404, 404]


# ----- Model resilience (plan 3.5) ---------------------------------------------------


def _refusing_url() -> str:
    """A local URL nothing listens on, so every connection is refused."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def test_a_down_llm_listener_opens_the_breaker_for_later_visits(
    served: tuple[str, FakeCredentialIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real composition root and adapter, against a listener that is down.
    options = {"base_url": _refusing_url()}
    monkeypatch.setenv("GOVERNOR_MODEL", json.dumps({"adapter": "anthropic", "options": options}))
    monkeypatch.setenv("GOVERNOR_MODEL_RESILIENCE__BREAKER_FAILURES", "2")
    (app, _), _ = compose(AgentWorkerSettings, wire)
    spec = _spec(served).model_copy(update={"model": "claude-haiku-4-5"})

    async def three_visits() -> list[str]:
        errors: list[str] = []
        for _ in range(3):
            _, events, status = await _visit(app, spec)
            failed = events[-1]
            assert isinstance(failed, PhaseRunFailed) and status.state is PhaseRunState.FAILED
            errors.append(failed.error)
        return errors

    first, second, third = asyncio.run(three_visits())
    assert first.startswith("ModelCallError") and second.startswith("ModelCallError")
    assert third.startswith("CircuitOpenError")


def test_a_model_call_past_its_timeout_fails_the_visit(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    class _Hang:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    model = resilient_model(_Hang(), ModelResilience(timeout_seconds=0.05))
    _, events, _ = asyncio.run(_visit(build_app(_wiring(model)), _spec(served)))
    failed = events[-1]
    assert isinstance(failed, PhaseRunFailed)
    assert failed.error.startswith("PortTimeoutError")


def test_the_breaker_lets_a_trial_through_after_its_reset_time() -> None:
    now = [0.0]
    inner = ScriptedModelClient([])  # every call fails: the script is empty
    model = resilient_model(
        inner, ModelResilience(breaker_failures=1, breaker_reset_seconds=30), clock=lambda: now[0]
    )
    request = ModelRequest(
        model="m",
        messages=(
            Message(
                role=MessageRole.USER, content=(Section(text="hi", source=Source.INSTRUCTION),)
            ),
        ),
        max_tokens=10,
    )

    async def calls() -> list[str]:
        seen: list[str] = []
        for advance in (0.0, 1.0, 30.0):
            now[0] += advance
            try:
                await model.complete(request)
            except Exception as exc:
                seen.append(type(exc).__name__)
        return seen

    failures = asyncio.run(calls())
    assert failures[1] == "CircuitOpenError"
    assert failures[0] == failures[2] != "CircuitOpenError"
    assert len(inner.requests) == 2


MOCK_KEY = "mock-provider-key"  # a dummy: the mock provider never sees a real key


async def _visits_through_mock_provider(
    mock: MockLlm, spec: PhaseSpec, resilience: ModelResilience, visits: int
) -> list[PhaseRunEvent]:
    """Run ``visits`` visits on the real Anthropic adapter against the mock provider,
    behind the worker's resilience decorators; return each visit's last event."""
    last: list[PhaseRunEvent] = []
    with serve_provider(mock) as url:
        # The gateway's part: attach the provider key (the worker holds none).
        async with httpx2.AsyncClient(headers={"x-api-key": MOCK_KEY}, timeout=30) as http:
            model = resilient_model(AnthropicMessagesClient(url, http), resilience)
            app = build_app(_wiring(model))
            for _ in range(visits):
                _, events, _ = await _visit(app, spec)
                last.append(events[-1])
    return last


def test_provider_errors_open_the_breaker_on_the_real_adapter(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    overloaded = MockTurn(error=MockError(status=529, kind="overloaded_error"))
    mock = MockLlm(api_key=MOCK_KEY)
    mock.load(MockScript(turns=(overloaded, overloaded, MockTurn(text="never sent"))))
    spec = _spec(served).model_copy(update={"model": "claude-haiku-4-5"})
    ended = asyncio.run(
        _visits_through_mock_provider(mock, spec, ModelResilience(breaker_failures=2), 3)
    )
    errors = [e.error for e in ended if isinstance(e, PhaseRunFailed)]
    assert len(errors) == 3
    assert errors[0].startswith("ModelCallError") and errors[1].startswith("ModelCallError")
    assert errors[2].startswith("CircuitOpenError")
    assert len(mock.state().calls) == 2  # the open breaker made no third call


def test_a_slow_provider_is_cut_off_by_the_timeout_on_the_real_adapter(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    mock = MockLlm(api_key=MOCK_KEY)
    mock.load(MockScript(turns=(MockTurn(text="late", delay_seconds=2.0),)))
    spec = _spec(served).model_copy(update={"model": "claude-haiku-4-5"})
    [ended] = asyncio.run(
        _visits_through_mock_provider(mock, spec, ModelResilience(timeout_seconds=0.2), 1)
    )
    assert isinstance(ended, PhaseRunFailed)
    assert ended.error.startswith("PortTimeoutError")


def test_refused_requests_do_not_open_the_breaker_for_other_visits(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    # One visit's requests are refused (a bad request): the listener is
    # healthy, so the next visit still reaches the model. A provider's 429 is
    # not a refusal any more (plan 3.3): it is a provider-wide limit.
    refused = MockTurn(error=MockError(status=400, kind="invalid_request_error"))
    mock = MockLlm(api_key=MOCK_KEY)
    done = MockCall(name="signal_transition", arguments={"trigger": "success", "reasoning": "ok"})
    mock.load(MockScript(turns=(refused, refused, MockTurn(calls=(done,)))))
    spec = _spec(served).model_copy(update={"model": "claude-haiku-4-5"})
    ended = asyncio.run(
        _visits_through_mock_provider(mock, spec, ModelResilience(breaker_failures=1), 3)
    )
    first, second, third = ended
    assert isinstance(first, PhaseRunFailed) and isinstance(second, PhaseRunFailed)
    assert first.error.startswith("ModelCallRefused")
    assert second.error.startswith("ModelCallRefused")
    assert isinstance(third, PhaseRunEnded) and third.outcome.trigger == "success"


# ----- the visit's token on its model calls (plan 3.3) --------------------------------


def _gateway_http(seen: list[str | None]) -> httpx2.AsyncClient:
    """The gateway's part on the LLM listener: note the caller's token, then send the
    provider key in its place (the provider never sees the token)."""

    async def swap(request: httpx2.Request) -> None:
        seen.append(request.headers.get("authorization"))
        request.headers.pop("authorization", None)
        request.headers["x-api-key"] = MOCK_KEY

    return httpx2.AsyncClient(event_hooks={"request": [swap]}, timeout=30)


def test_each_visits_model_calls_carry_that_visits_own_token(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    """The worker sends the visit's phase token to the LLM listener, the same one its
    MCP session holds, and another visit's calls carry the other visit's token."""
    from governor_agent_worker.wiring import ResilientModels, phase_session

    done = MockCall(name="signal_transition", arguments={"trigger": "success", "reasoning": "ok"})
    mock = MockLlm(api_key=MOCK_KEY)
    mock.load(MockScript(turns=(MockTurn(calls=(done,)), MockTurn(calls=(done,)))))
    first = _spec(served).model_copy(update={"model": "claude-haiku-4-5"})
    second = _spec(served).model_copy(update={"model": "claude-haiku-4-5", "visit": 1})
    assert first.token.get_secret_value() != second.token.get_secret_value()
    seen: list[str | None] = []

    async def visits() -> list[PhaseRunEvent]:
        with serve_provider(mock) as url:
            async with _gateway_http(seen) as http:
                wiring = VisitWiring(
                    reference_runtime(
                        AnthropicMessagesClient(url, http),
                        resilience=ResilientModels(ModelResilience()),
                    ),
                    None,
                    caller_session=lambda spec, caller: phase_session(
                        spec, caller=caller, verify=False
                    ),
                )
                app = build_app(wiring)
                return [(await _visit(app, spec))[1][-1] for spec in (first, second)]

    ended = asyncio.run(visits())
    assert all(isinstance(e, PhaseRunEnded) for e in ended), ended
    assert seen == [
        f"Bearer {first.token.get_secret_value()}",
        f"Bearer {second.token.get_secret_value()}",
    ]
    assert not any(call.had_caller_token for call in mock.state().calls)


def test_a_spec_priced_from_another_catalog_is_refused(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    """The engine's and the worker's model catalogs must be the same (plan 3.3)."""
    wiring = VisitWiring(
        reference_runtime(ScriptedModelClient([finish("success")])),
        None,
        open_session=_open,
        catalog_digest="a" * 64,
    )
    app = build_app(wiring)
    other = _spec(served).model_copy(update={"model_catalog_digest": "b" * 64})
    same = _spec(served).model_copy(update={"model_catalog_digest": "a" * 64})

    async def start(spec: PhaseSpec) -> int:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://worker") as client:
            return (await client.post("/phase-runs", content=spec.to_wire())).status_code

    assert asyncio.run(start(other)) == 422
    _, events, _ = asyncio.run(_visit(app, same))
    assert isinstance(events[-1], PhaseRunEnded)
