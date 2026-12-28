"""The worker's composition root: the only module that names concrete adapters.

For each visit the worker builds a fresh gate chain, the core's generic
gates then the domain pack's (architecture 7.7), and a reference runtime
whose session opens on the visit's gateway URL with the visit's token,
renewed through the engine's refresh endpoint when the spec names one
(:func:`phase_session`). At
startup it refuses a runtime that cannot honour the gates
(``check_runtime_supports``), before any paid call. Every tool call the
visit makes runs through the ``Monitoring`` decorator, so it gets a tool span
named by the span contract (plan 1.6), and so does every model call, as an
``LLM`` span. Each visit runs inside the engine's phase span context
(``PhaseSpec.span_context``, plan 3.4), so those spans, and the gateway's
spans for the same requests, nest under the phase span.

The model is wrapped once, for the worker's lifetime (:func:`resilient_model`,
plan 3.5): a per-call timeout inside a circuit breaker, so a timeout counts as
a failure and the breaker's state is shared by every visit, since they all
reach the same gateway. The runtime adds a budget breaker per visit, over the
visit's ledger. There is no retry decorator: retries belong to the gateway.
Each visit's monitoring decorator wraps that, outermost, so a refused or
timed-out call is recorded on its LLM span.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import httpx2
from starlette.applications import Starlette

from governor_agent_worker.app import PhaseRunService, UnknownPhaseError, create_app
from governor_agent_worker.settings import AgentWorkerSettings, ModelResilience
from governor_core.composition import Resolver
from governor_core.decorators import CircuitBreaker, Monitoring, Timeout, decorate
from governor_core.events import EventBus
from governor_core.gates import generic_gates
from governor_core.hooks import PhaseHooks, check_runtime_supports
from governor_core.lifecycle.triggers import choose_budget_exhausted_trigger
from governor_core.ports.domain import DOMAIN_PORT, DomainPack
from governor_core.ports.model import MODEL_PORT, ModelClient
from governor_core.ports.monitor import (
    MONITOR_PORT,
    AsgiApp,
    Monitor,
    NoopMonitor,
    SpanKind,
    traced_asgi,
)
from governor_core.ports.runtime import AgentRuntime, PhaseSpec
from governor_core.ports.tools import TOOL_SESSION_PORT, ToolSession
from governor_core.registry import Registry
from governor_core.telemetry import PHASE, RUN_ID, PhaseAttr
from governor_core.types.json import JsonValue
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS
from governor_runtime.mcp_session import open_mcp_session
from governor_runtime.runtime import REFERENCE_CAPABILITIES, ReferenceRuntime
from governor_runtime.token_refresh import RefreshingBearer

__all__ = [
    "VisitWiring",
    "build_app",
    "monitored_sessions",
    "phase_session",
    "resilient_model",
    "visit_attributes",
    "wire",
]

type SessionOpener = Callable[[PhaseSpec], AbstractAsyncContextManager[ToolSession]]


def visit_attributes(spec: PhaseSpec) -> dict[str, JsonValue]:
    """The run, phase and visit every worker span of ``spec``'s visit carries, so
    its spans can be filtered by them (and Phoenix groups them by session)."""
    return {RUN_ID: spec.run_id, PHASE: spec.phase, PhaseAttr.VISIT: spec.visit}


def resilient_model(
    model: ModelClient,
    settings: ModelResilience,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> ModelClient:
    """``model`` behind a per-call timeout, inside a circuit breaker.

    The timeout is innermost, so a call it cancels is a ``PortTimeoutError``
    the breaker counts as a failure. An open breaker refuses at once with
    ``CircuitOpenError``, which fails the visit, instead of letting every
    visit wait out the timeout on a gateway that is down. ``clock`` is the
    breaker's (monotonic seconds); inject one in tests.
    """
    timed = decorate(
        model, Timeout(settings.timeout_seconds), port=MODEL_PORT.name, methods=("complete",)
    )
    breaker = CircuitBreaker(
        failure_threshold=settings.breaker_failures,
        reset_after=settings.breaker_reset_seconds,
        clock=clock,
    )
    return decorate(timed, breaker, port=MODEL_PORT.name, methods=("complete",))


def monitored_sessions(open_session: SessionOpener, monitor: Monitor) -> SessionOpener:
    """``open_session`` with each session's tool calls wrapped in ``Monitoring``,
    each tool span carrying :func:`visit_attributes`."""

    @asynccontextmanager
    async def opened(spec: PhaseSpec) -> AsyncIterator[ToolSession]:
        async with open_session(spec) as session:
            yield decorate(
                session,
                Monitoring(monitor, SpanKind.TOOL, attributes=visit_attributes(spec)),
                port=TOOL_SESSION_PORT.name,
                methods=("call_tool",),
            )

    return opened


@asynccontextmanager
async def phase_session(
    spec: PhaseSpec,
    *,
    verify: str | bool = True,
    engine_verify: str | bool = True,
) -> AsyncIterator[ToolSession]:
    """The visit's gateway session. When the spec names a refresh endpoint and
    the token's expiry, the token is renewed through the engine as it ages;
    otherwise it is sent as it is until it expires."""
    if spec.refresh_url is None or spec.token_expires_at is None:
        async with open_mcp_session(
            str(spec.mcp_url), spec.token, denials=AGENTGATEWAY_DENIALS, verify=verify
        ) as session:
            yield session
        return
    async with httpx2.AsyncClient(verify=engine_verify) as client:
        auth = RefreshingBearer(
            spec.token,
            expires_at=spec.token_expires_at,
            refresh_url=str(spec.refresh_url),
            client=client,
        )
        async with open_mcp_session(
            str(spec.mcp_url), spec.token, denials=AGENTGATEWAY_DENIALS, verify=verify, auth=auth
        ) as session:
            yield session


class VisitWiring:
    """Builds each visit's gates and runtime from the worker's ports."""

    def __init__(
        self,
        model: ModelClient,
        domain: DomainPack | None,
        *,
        open_session: SessionOpener,
        monitor: Monitor | None = None,
        success_trigger: str = "success",
        max_tokens: int = 4096,
    ) -> None:
        self.monitor: Monitor = monitor or NoopMonitor()
        self._model = model
        self._domain = domain
        self._open_session = monitored_sessions(open_session, self.monitor)
        self._lifecycle = domain.lifecycle() if domain is not None else None
        self._success = (
            self._lifecycle.success_trigger if self._lifecycle is not None else success_trigger
        )
        self._max_tokens = max_tokens

    def stuck_trigger(self, spec: PhaseSpec) -> str:
        """The trigger a stuck visit exits with: the phase's budget-exhausted trigger."""
        lifecycle = self._lifecycle
        if lifecycle is None:
            return choose_budget_exhausted_trigger(
                spec.triggers, preference=(), success_trigger=self._success
            )
        try:
            return lifecycle.budget_exhausted_trigger(spec.phase)
        except KeyError:
            raise UnknownPhaseError(
                f"phase {spec.phase!r} is not in the {lifecycle.domain!r} lifecycle"
            ) from None

    def hooks(self, spec: PhaseSpec) -> PhaseHooks:
        domain_gates = self._domain.phase_gates() if self._domain is not None else ()
        return PhaseHooks(
            (
                *generic_gates(self.stuck_trigger(spec), finish_tool=spec.finish_tool.name),
                *domain_gates,
            )
        )

    def runtime(self, bus: EventBus, spec: PhaseSpec) -> AgentRuntime:
        # Each visit's model calls get an LLM span carrying its run, phase and
        # visit, as its tool spans do (plan 3.4).
        model = decorate(
            self._model,
            Monitoring(self.monitor, SpanKind.LLM, attributes=visit_attributes(spec)),
            port=MODEL_PORT.name,
            methods=("complete",),
        )
        return ReferenceRuntime(
            model,
            self._open_session,
            bus,
            success_trigger=self._success,
            max_tokens=self._max_tokens,
        )

    def check(self) -> None:
        """Refuse to start if the runtime cannot honour the gates (architecture 7.7)."""
        domain_gates = self._domain.phase_gates() if self._domain is not None else ()
        check_runtime_supports(
            REFERENCE_CAPABILITIES, PhaseHooks((*generic_gates(self._success), *domain_gates))
        )


def build_app(wiring: VisitWiring, *, keep: int = 100) -> Starlette:
    wiring.check()
    return create_app(
        PhaseRunService(wiring.runtime, wiring.hooks, keep=keep, monitor=wiring.monitor),
        on_shutdown=wiring.monitor.shutdown,
    )


def wire(settings: AgentWorkerSettings, adapters: Resolver) -> tuple[AsgiApp, AgentWorkerSettings]:
    """The composition root's ``wire`` function (``governor_core.composition.compose``).

    Returns the app and the settings it was built from, so the entrypoint
    serves with the same, once-read configuration. The app is wrapped in the
    monitor's server tracing when it has one (plan 3.4).
    """
    model = resilient_model(
        adapters.resolve(Registry(MODEL_PORT), settings.model), settings.model_resilience
    )
    monitor = adapters.resolve(Registry(MONITOR_PORT), settings.monitor)
    domain = adapters.resolve(Registry(DOMAIN_PORT), settings.domain) if settings.domain else None
    verify: str | bool = settings.gateway_ca_bundle or True
    engine_verify: str | bool = settings.engine_ca_bundle or verify

    def open_session(spec: PhaseSpec) -> AbstractAsyncContextManager[ToolSession]:
        return phase_session(spec, verify=verify, engine_verify=engine_verify)

    wiring = VisitWiring(
        model,
        domain,
        open_session=open_session,
        monitor=monitor,
        success_trigger=settings.success_trigger,
        max_tokens=settings.max_tokens,
    )
    app = build_app(wiring, keep=settings.finished_runs_kept)
    return traced_asgi(monitor, app), settings
