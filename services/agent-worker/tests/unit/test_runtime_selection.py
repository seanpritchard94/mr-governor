"""Runtime selection (plan 7.2): the worker's composition root runs the runtime
``GOVERNOR_RUNTIME`` names, and refuses at startup a runtime whose declared
capabilities cannot honour the gates.

The Pydantic AI runtime is driven through the real composition root and a
real MCP session on the testkit's HTTP gateway, with its model on a stand-in
for the gateway's LLM listener in front of the mock provider (plan 3.6).
"""

import asyncio
import json
import logging
from collections.abc import Iterator
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import dataclass, field
from datetime import timedelta

import httpx2
import pytest
from pydantic import HttpUrl, SecretStr, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from governor_agent_worker.settings import AgentWorkerSettings
from governor_agent_worker.wiring import VisitWiring, build_app, wire
from governor_core.composition import compose
from governor_core.events import EventBus, ToolCalled
from governor_core.hooks import (
    BaseGate,
    BeforeTool,
    Exit,
    GateDecision,
    RuntimeCapability,
    UnsupportedHooksError,
)
from governor_core.lifecycle import parse_lifecycle
from governor_core.phase_runs import (
    PHASE_RUN_EVENT,
    PhaseRunAccepted,
    PhaseRunEnded,
    PhaseRunEvent,
    PhaseRunFailed,
)
from governor_core.policy import PolicyModel, Role, RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.ports.credentials import TokenRequest
from governor_core.ports.domain import StubDomainPack
from governor_core.ports.monitor import AsgiApp
from governor_core.ports.runtime import AgentRuntime, PhaseOutcome, PhaseSpec, StubAgentRuntime
from governor_core.ports.tools import ToolSession
from governor_core.types.messages import Section, Source
from governor_runtime.finish import finish_tool_spec
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.gateway.http import HttpGateway, serve_asgi, serve_http_gateway
from governor_testkit.mock_llm import (
    MockCall,
    MockError,
    MockLlm,
    MockScript,
    MockTurn,
    serve_provider,
)
from governor_testkit.sample_server import SAMPLE_TARGET, sample_server

RUN = "run-p"
ROLE = "contract.agent"
ECHO = QualifiedTool.parse(f"{SAMPLE_TARGET}/echo")
TRIGGERS = ("success", "data_issue")
MOCK_KEY = "mock-provider-key"  # a dummy: the mock provider never sees a real key


@pytest.fixture(scope="module")
def served() -> Iterator[tuple[str, FakeCredentialIssuer]]:
    issuer = FakeCredentialIssuer()
    role = Role(name=ROLE, kind=RoleKind.AGENT, tools=frozenset({ECHO}))
    gateway = HttpGateway(PolicyModel(roles={ROLE: role}, catalog=frozenset({ECHO})), issuer)
    gateway.mount(SAMPLE_TARGET, sample_server(), run_id=RUN)
    with serve_http_gateway(gateway) as base:
        yield base, issuer


def _spec(served: tuple[str, FakeCredentialIssuer]) -> PhaseSpec:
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
        phase="Work",
        visit=0,
        system=(Section(text="Work the data.", source=Source.INSTRUCTION, key="frame"),),
        mcp_url=HttpUrl(f"{base}/runs/{RUN}/mcp"),
        token=SecretStr(token.get_secret_value()),
        model_tier="standard",
        model="claude-haiku-5-5",
        triggers=TRIGGERS,
        finish_tool=finish_tool_spec(TRIGGERS),
    )


@dataclass
class _Listener:
    """A stand-in for the gateway's LLM listener: it records the caller's headers,
    then does the gateway's part (drop the caller's token, attach the provider
    key) and passes the request to the mock provider."""

    provider: str
    seen: list[dict[str, str]] = field(default_factory=list)

    def app(self) -> Starlette:
        async def forward(request: Request) -> Response:
            headers = {k.lower(): v for k, v in request.headers.items()}
            self.seen.append(headers)
            async with httpx2.AsyncClient(timeout=30) as client:
                reply = await client.post(
                    f"{self.provider}{request.url.path}",
                    content=await request.body(),
                    headers={
                        "content-type": "application/json",
                        "anthropic-version": headers.get("anthropic-version", "2023-06-01"),
                        "x-api-key": MOCK_KEY,
                    },
                )
            return Response(
                reply.content,
                status_code=reply.status_code,
                media_type=reply.headers.get("content-type"),
            )

        return Starlette(routes=[Route("/v1/messages", forward, methods=["POST"])])


@contextmanager
def _llm_listener(mock: MockLlm) -> Iterator[tuple[str, _Listener]]:
    with serve_provider(mock) as provider:
        listener = _Listener(provider)
        with serve_asgi(listener.app(), name="LLM listener stand-in") as url:
            yield url, listener


def _events(body: str) -> list[PhaseRunEvent]:
    return [
        PHASE_RUN_EVENT.validate_json(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


async def _visits(app: AsgiApp, spec: PhaseSpec, count: int) -> list[list[PhaseRunEvent]]:
    out: list[list[PhaseRunEvent]] = []
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://worker") as client:
        for _ in range(count):
            started = await client.post("/phase-runs", content=spec.to_wire())
            assert started.status_code == 201, started.text
            accepted = PhaseRunAccepted.model_validate_json(started.content)
            out.append(_events((await client.get(accepted.events)).text))
    return out


def _select_pydantic_ai(monkeypatch: pytest.MonkeyPatch, llm_url: str) -> None:
    monkeypatch.delenv("GOVERNOR_MODEL", raising=False)
    runtime = {"kind": "pydantic-ai", "llm_url": llm_url}
    monkeypatch.setenv("GOVERNOR_RUNTIME", json.dumps(runtime))


def test_the_pydantic_ai_runtime_runs_a_visit_through_the_composition_root(
    served: tuple[str, FakeCredentialIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    mock = MockLlm(api_key=MOCK_KEY)
    done = MockCall(name="signal_transition", arguments={"trigger": "success", "reasoning": "ok"})
    mock.load(
        MockScript(
            turns=(
                MockTurn(calls=(MockCall(name=str(ECHO), arguments={"text": "hi"}),)),
                MockTurn(calls=(done,)),
            )
        )
    )
    spec = _spec(served)
    with _llm_listener(mock) as (url, listener):
        _select_pydantic_ai(monkeypatch, url)
        (app, settings), _ = compose(AgentWorkerSettings, wire)
        [events] = asyncio.run(_visits(app, spec, 1))

    assert settings.runtime.kind == "pydantic-ai"
    assert [type(e) for e in events] == [ToolCalled, PhaseRunEnded]
    called, ended = events
    assert isinstance(called, ToolCalled) and called.tool == str(ECHO) and not called.is_error
    assert isinstance(ended, PhaseRunEnded) and ended.outcome.trigger == "success"
    assert ended.outcome.stats.tool_calls == 1 and ended.outcome.cost.usd > 0
    # Two model turns, each with the phase token as the only credential.
    assert len(listener.seen) == 2
    for headers in listener.seen:
        assert headers["authorization"] == f"Bearer {spec.token.get_secret_value()}"
        assert "x-api-key" not in headers


def test_the_worker_breaker_and_timeout_wrap_the_pydantic_ai_model(
    served: tuple[str, FakeCredentialIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    # One breaker for the worker: two overloaded visits open it, and the
    # third fails without reaching the listener.
    overloaded = MockTurn(error=MockError(status=529, kind="overloaded_error"))
    mock = MockLlm(api_key=MOCK_KEY)
    mock.load(MockScript(turns=(overloaded, overloaded, MockTurn(text="never sent"))))
    with _llm_listener(mock) as (url, listener):
        _select_pydantic_ai(monkeypatch, url)
        monkeypatch.setenv("GOVERNOR_MODEL_RESILIENCE__BREAKER_FAILURES", "2")
        (app, _), _ = compose(AgentWorkerSettings, wire)
        visits = asyncio.run(_visits(app, _spec(served), 3))

    errors = [v[-1].error for v in visits if isinstance(v[-1], PhaseRunFailed)]
    assert len(errors) == 3
    assert errors[0].startswith("PydanticAIModelError")
    assert errors[1].startswith("PydanticAIModelError")
    assert errors[2].startswith("CircuitOpenError")
    assert len(listener.seen) == 2 and len(mock.state().calls) == 2


def test_a_slow_model_call_is_cut_off_by_the_worker_timeout(
    served: tuple[str, FakeCredentialIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    mock = MockLlm(api_key=MOCK_KEY)
    mock.load(MockScript(turns=(MockTurn(text="late", delay_seconds=2.0),)))
    with _llm_listener(mock) as (url, _):
        _select_pydantic_ai(monkeypatch, url)
        monkeypatch.setenv("GOVERNOR_MODEL_RESILIENCE__TIMEOUT_SECONDS", "0.2")
        (app, _), _ = compose(AgentWorkerSettings, wire)
        [events] = asyncio.run(_visits(app, _spec(served), 1))
    failed = events[-1]
    assert isinstance(failed, PhaseRunFailed) and failed.error.startswith("PortTimeoutError")


def test_an_unused_model_selection_is_warned_about(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The image sets GOVERNOR_MODEL for the reference runtime; Pydantic AI does not use it.
    monkeypatch.setenv(
        "GOVERNOR_MODEL", '{"adapter": "anthropic", "options": {"base_url": "https://gw:4443"}}'
    )
    monkeypatch.setenv(
        "GOVERNOR_RUNTIME", '{"kind": "pydantic-ai", "llm_url": "https://agentgateway:4443"}'
    )
    with caplog.at_level(logging.WARNING, logger="governor_agent_worker.wiring"):
        (app, _), _ = compose(AgentWorkerSettings, wire)
    assert isinstance(app, Starlette)
    assert "GOVERNOR_MODEL is set but not used" in caplog.text


def test_the_pydantic_ai_runtime_needs_the_listener_url() -> None:
    with pytest.raises(ValidationError, match="llm_url"):
        AgentWorkerSettings.model_validate({"runtime": {"kind": "pydantic-ai"}})


def test_an_unknown_runtime_is_refused() -> None:
    with pytest.raises(ValidationError):
        AgentWorkerSettings.model_validate(
            {"runtime": {"kind": "langgraph"}, "model": {"adapter": "anthropic"}}
        )


# ----- the startup capability check (architecture 7.7) ----------------------------


class _NeedsBeforeTool(BaseGate):
    """A domain gate that exits from ``before_tool``."""

    emits = frozenset({RuntimeCapability.FORCED_EXIT})

    def before_tool(self, event: BeforeTool) -> GateDecision:
        return Exit(trigger="data_issue", reason="stop")


def _domain() -> StubDomainPack:
    lifecycle = parse_lifecycle(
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
    return StubDomainPack(lifecycle, gates=(_NeedsBeforeTool(),))


def _no_session(spec: PhaseSpec) -> AbstractAsyncContextManager[ToolSession]:
    raise AssertionError("no visit runs")


def _declaring(capabilities: frozenset[RuntimeCapability]) -> VisitWiring:
    def build(
        open_session: object, bus: EventBus, success: str, caller: object, spec: object
    ) -> AgentRuntime:
        return StubAgentRuntime(PhaseOutcome(trigger=success), capabilities=capabilities)

    return VisitWiring(build, _domain(), open_session=_no_session)


def test_the_worker_refuses_a_runtime_that_cannot_honour_the_domain_gates() -> None:
    lacking = frozenset(RuntimeCapability) - {RuntimeCapability.BEFORE_TOOL}
    with pytest.raises(UnsupportedHooksError) as refused:
        build_app(_declaring(lacking))
    assert refused.value.missing["_NeedsBeforeTool"] == {RuntimeCapability.BEFORE_TOOL}


def test_the_worker_starts_a_runtime_that_honours_every_gate() -> None:
    assert isinstance(build_app(_declaring(frozenset(RuntimeCapability))), Starlette)


def test_the_check_reads_the_selected_runtime_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    # Both shipped runtimes declare what the data-science pack's gates need.
    for runtime in (
        None,
        '{"kind": "pydantic-ai", "llm_url": "https://agentgateway:4443"}',
    ):
        monkeypatch.setenv(
            "GOVERNOR_MODEL", '{"adapter": "anthropic", "options": {"base_url": "https://gw"}}'
        )
        monkeypatch.setenv("GOVERNOR_DOMAIN", '{"adapter": "data-science"}')
        if runtime is None:
            monkeypatch.delenv("GOVERNOR_RUNTIME", raising=False)
        else:
            monkeypatch.setenv("GOVERNOR_RUNTIME", runtime)
        (app, _), _ = compose(AgentWorkerSettings, wire)
        assert isinstance(app, Starlette)
