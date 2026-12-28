"""The phase-run API end to end: the worker drives a scripted model through a real
MCP session on the testkit's HTTP gateway, and streams the visit's events."""

import asyncio
from collections.abc import Iterator
from contextlib import AbstractAsyncContextManager
from datetime import timedelta

import httpx2
import pytest
from pydantic import HttpUrl, SecretStr

from governor_agent_worker.app import PhaseRunService, create_app
from governor_agent_worker.wiring import VisitWiring, build_app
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
from governor_core.ports.model import ModelClient
from governor_core.ports.monitor import SpanKind
from governor_core.ports.runtime import PhaseSpec
from governor_core.ports.tools import ToolSession
from governor_core.types.messages import Section, Source
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS
from governor_runtime.finish import finish_tool_spec
from governor_runtime.mcp_session import open_mcp_session
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.gateway.http import HttpGateway, serve_http_gateway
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
    return VisitWiring(model, domain, open_session=_open)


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
    app = build_app(VisitWiring(model, None, open_session=_open, monitor=monitor))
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
    app = build_app(VisitWiring(model, None, open_session=_open, monitor=worker))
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
    app = build_app(VisitWiring(model, None, open_session=_open, monitor=worker))
    asyncio.run(_visit(app, _spec(served)))
    assert worker.spans and all(s.remote_parent_id is None for s in worker.spans)


def test_the_worker_flushes_its_monitor_on_shutdown() -> None:
    monitor = InMemoryMonitor()
    app = build_app(VisitWiring(ScriptedModelClient([]), None, open_session=_open, monitor=monitor))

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
