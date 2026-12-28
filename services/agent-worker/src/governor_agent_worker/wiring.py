"""The worker's composition root: the only module that names concrete adapters.

For each visit the worker builds a fresh gate chain, the core's generic
gates then the domain pack's (architecture 7.7), and a reference runtime
whose session opens on the visit's gateway URL with the visit's token,
renewed through the engine's refresh endpoint when the spec names one
(:func:`phase_session`). At
startup it refuses a runtime that cannot honour the gates
(``check_runtime_supports``), before any paid call. Every tool call the
visit makes runs through the ``Monitoring`` decorator, so it gets a tool span
named by the span contract (plan 1.6).

The model client is bound to each visit's caller credential (plan 3.3): the
LLM listener requires the visit's phase token, so the session and the model
calls share one :class:`~governor_agent_worker.caller.VisitCaller`, renewed
through the engine as it ages. It knows how the gateway refuses a model call
over the visit's limit (``AGENTGATEWAY_MODEL_LIMIT``), and the worker refuses
a visit the engine priced from another model catalog than the client's.

Each visit's client is wrapped (:class:`ResilientModels`, plan 3.5) in a
per-call timeout inside a circuit breaker, so a timeout counts as a failure;
the breaker is the worker's, shared by every visit, since they all reach the
same gateway. The runtime adds a budget breaker per visit, over the
visit's ledger. There is no retry decorator: retries belong to the gateway.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import httpx2
from starlette.applications import Starlette

from governor_agent_worker.app import (
    CatalogMismatchError,
    PhaseRunService,
    UnknownPhaseError,
    create_app,
)
from governor_agent_worker.caller import StaticBearer, VisitCaller
from governor_agent_worker.settings import AgentWorkerSettings, ModelResilience
from governor_core.composition import Resolver
from governor_core.decorators import CircuitBreaker, Monitoring, Timeout, decorate
from governor_core.events import EventBus
from governor_core.gates import generic_gates
from governor_core.hooks import PhaseHooks, check_runtime_supports
from governor_core.lifecycle.triggers import choose_budget_exhausted_trigger
from governor_core.model_bridge import BridgeModelClient
from governor_core.ports.domain import DOMAIN_PORT, DomainPack
from governor_core.ports.model import MODEL_PORT, CallerBoundModelClient, ModelClient
from governor_core.ports.monitor import MONITOR_PORT, Monitor, NoopMonitor, SpanKind
from governor_core.ports.runtime import AgentRuntime, PhaseSpec
from governor_core.ports.tools import TOOL_SESSION_PORT, ToolSession
from governor_core.registry import Registry
from governor_core.telemetry import PHASE, RUN_ID, PhaseAttr
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS, AGENTGATEWAY_MODEL_LIMIT
from governor_runtime.mcp_session import open_mcp_session
from governor_runtime.runtime import REFERENCE_CAPABILITIES, ReferenceRuntime
from governor_runtime.token_refresh import RefreshingBearer

__all__ = [
    "ResilientModels",
    "VisitWiring",
    "build_app",
    "monitored_sessions",
    "phase_session",
    "resilient_model",
    "wire",
]

type SessionOpener = Callable[[PhaseSpec], AbstractAsyncContextManager[ToolSession]]
type CallerSessionOpener = Callable[
    [PhaseSpec, VisitCaller], AbstractAsyncContextManager[ToolSession]
]
"""Opens a visit's session and sets the visit's caller credential."""


class ResilientModels:
    """Wraps model clients in a per-call timeout inside the worker's one circuit breaker.

    The timeout is innermost, so a call it cancels is a ``PortTimeoutError``
    the breaker counts as a failure. An open breaker refuses at once with
    ``CircuitOpenError``, which fails the visit, instead of letting every
    visit wait out the timeout on a gateway that is down. Every client
    :meth:`wrap` returns shares the breaker. ``clock`` is the breaker's
    (monotonic seconds); inject one in tests.
    """

    def __init__(
        self, settings: ModelResilience, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._timeout = Timeout(settings.timeout_seconds)
        self._breaker = CircuitBreaker(
            failure_threshold=settings.breaker_failures,
            reset_after=settings.breaker_reset_seconds,
            clock=clock,
        )

    def wrap(self, model: ModelClient) -> ModelClient:
        timed = decorate(model, self._timeout, port=MODEL_PORT.name, methods=("complete",))
        return decorate(timed, self._breaker, port=MODEL_PORT.name, methods=("complete",))


def resilient_model(
    model: ModelClient,
    settings: ModelResilience,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> ModelClient:
    """``model`` behind a per-call timeout, inside a circuit breaker of its own."""
    return ResilientModels(settings, clock=clock).wrap(model)


def monitored_sessions(open_session: SessionOpener, monitor: Monitor) -> SessionOpener:
    """``open_session`` with each session's tool calls wrapped in ``Monitoring``.

    Each tool span carries the visit's run, phase and visit, so it can be
    found by them while it is not yet nested under its phase span.
    """

    @asynccontextmanager
    async def opened(spec: PhaseSpec) -> AsyncIterator[ToolSession]:
        async with open_session(spec) as session:
            yield decorate(
                session,
                Monitoring(
                    monitor,
                    SpanKind.TOOL,
                    attributes={
                        RUN_ID: spec.run_id,
                        PHASE: spec.phase,
                        PhaseAttr.VISIT: spec.visit,
                    },
                ),
                port=TOOL_SESSION_PORT.name,
                methods=("call_tool",),
            )

    return opened


@asynccontextmanager
async def phase_session(
    spec: PhaseSpec,
    *,
    caller: VisitCaller | None = None,
    verify: str | bool = True,
    engine_verify: str | bool = True,
) -> AsyncIterator[ToolSession]:
    """The visit's gateway session. When the spec names a refresh endpoint and
    the token's expiry, the token is renewed through the engine as it ages;
    otherwise it is sent as it is until it expires. ``caller`` receives the
    visit's credential, for its model calls (plan 3.3)."""
    if spec.refresh_url is None or spec.token_expires_at is None:
        static = StaticBearer(spec.token)
        if caller is not None:
            caller.use(static)
        async with open_mcp_session(
            str(spec.mcp_url), spec.token, denials=AGENTGATEWAY_DENIALS, verify=verify, auth=static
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
        if caller is not None:
            caller.use(auth)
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
        open_session: SessionOpener | None = None,
        caller_session: CallerSessionOpener | None = None,
        monitor: Monitor | None = None,
        success_trigger: str = "success",
        max_tokens: int = 4096,
        resilience: ResilientModels | None = None,
        catalog_digest: str | None = None,
    ) -> None:
        """Give one of ``open_session`` and ``caller_session``. With
        ``caller_session``, which also sets the visit's :class:`VisitCaller`,
        a ``CallerBoundModelClient`` sends each visit's model calls with the
        visit's token (plan 3.3). ``resilience`` wraps each visit's client;
        ``catalog_digest`` is the client's catalog, which every spec's must
        match."""
        if (open_session is None) == (caller_session is None):
            raise ValueError("give exactly one of open_session and caller_session")
        self._model = model
        self._domain = domain
        self.monitor: Monitor = monitor or NoopMonitor()
        self._caller_session = caller_session
        self._open_session = (
            monitored_sessions(open_session, self.monitor) if open_session is not None else None
        )
        self._resilience = resilience
        self._catalog_digest = catalog_digest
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
        expected = spec.model_catalog_digest
        if self._catalog_digest is not None and expected not in (None, self._catalog_digest):
            raise CatalogMismatchError(
                "the engine priced this visit from another model catalog than the worker's "
                "model client reads: give both the same catalog file"
            )
        domain_gates = self._domain.phase_gates() if self._domain is not None else ()
        return PhaseHooks(
            (
                *generic_gates(self.stuck_trigger(spec), finish_tool=spec.finish_tool.name),
                *domain_gates,
            )
        )

    def runtime(self, bus: EventBus) -> AgentRuntime:
        model = self._model
        open_session = self._open_session
        caller_session = self._caller_session
        if caller_session is not None:
            caller = VisitCaller()

            def opener(spec: PhaseSpec) -> AbstractAsyncContextManager[ToolSession]:
                return caller_session(spec, caller)

            open_session = monitored_sessions(opener, self.monitor)
            if isinstance(model, CallerBoundModelClient):
                model = model.for_caller(caller)
        if self._resilience is not None:
            model = self._resilience.wrap(model)
        if open_session is None:  # unreachable: __init__ requires one of the two
            raise RuntimeError("no session opener")
        return ReferenceRuntime(
            model,
            open_session,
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
        PhaseRunService(wiring.runtime, wiring.hooks, keep=keep),
        on_shutdown=wiring.monitor.shutdown,
    )


def wire(
    settings: AgentWorkerSettings, adapters: Resolver
) -> tuple[Starlette, AgentWorkerSettings]:
    """The composition root's ``wire`` function (``governor_core.composition.compose``).

    Returns the app and the settings it was built from, so the entrypoint
    serves with the same, once-read configuration.
    """
    model = adapters.resolve(Registry(MODEL_PORT), settings.model)
    catalog_digest: str | None = None
    if isinstance(model, BridgeModelClient):
        catalog_digest = model.catalog.digest()
        model = model.with_limit_refusal(AGENTGATEWAY_MODEL_LIMIT)
    monitor = adapters.resolve(Registry(MONITOR_PORT), settings.monitor)
    domain = adapters.resolve(Registry(DOMAIN_PORT), settings.domain) if settings.domain else None
    verify: str | bool = settings.gateway_ca_bundle or True
    engine_verify: str | bool = settings.engine_ca_bundle or verify

    def open_session(
        spec: PhaseSpec, caller: VisitCaller
    ) -> AbstractAsyncContextManager[ToolSession]:
        return phase_session(spec, caller=caller, verify=verify, engine_verify=engine_verify)

    wiring = VisitWiring(
        model,
        domain,
        caller_session=open_session,
        monitor=monitor,
        success_trigger=settings.success_trigger,
        max_tokens=settings.max_tokens,
        resilience=ResilientModels(settings.model_resilience),
        catalog_digest=catalog_digest,
    )
    return build_app(wiring, keep=settings.finished_runs_kept), settings
