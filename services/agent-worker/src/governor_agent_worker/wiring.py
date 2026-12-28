"""The worker's composition root: the only module that names concrete adapters.

For each visit the worker builds a fresh gate chain, the core's generic
gates then the domain pack's (architecture 7.7), and a runtime whose session
opens on the visit's gateway URL with the visit's token, renewed through the
engine's refresh endpoint when the spec names one (:func:`phase_session`).
The runtime is the one ``GOVERNOR_RUNTIME`` selects: the reference runtime
(:func:`reference_runtime`) or the Pydantic AI runtime
(:func:`pydantic_ai_runtime`, plan 7.2). At startup the worker builds the
selected runtime once and refuses to serve if the capabilities it declares
cannot honour the gates (``check_runtime_supports``), before any paid call.
Every tool call the visit makes runs through the ``Monitoring`` decorator, so
it gets a tool span named by the span contract (plan 1.6), and on the
reference runtime so does every model call, as an ``LLM`` span. Each visit
runs inside the engine's phase span context (``PhaseSpec.span_context``, plan
3.4), so those spans, and the gateway's spans for the same requests, nest
under the phase span.

The model client is bound to each visit's caller credential (plan 3.3): the
LLM listener requires the visit's phase token, so the session and the model
calls share one :class:`~governor_agent_worker.caller.VisitCaller`, renewed
through the engine as it ages. On the reference runtime the worker knows how
the gateway refuses a model call over the visit's limit
(``AGENTGATEWAY_MODEL_LIMIT``), and refuses a visit the engine priced from
another model catalog than the client's.

The model's resilience is built once, for the worker's lifetime (plan 3.5): a
per-call timeout inside a circuit breaker (:func:`resilience_interceptors`),
so a timeout counts as a failure and the breaker's state is shared by every
visit, since they all reach the same gateway. The reference runtime gets them
as decorators on each visit's ``ModelClient`` (:class:`ResilientModels`); the
Pydantic AI runtime runs the same two around each model request
(``model_interceptors``). Each runtime adds a budget breaker per visit, over
the visit's ledger. There is no retry decorator: retries belong to the gateway.
Each visit's monitoring decorator wraps that, outermost, so a refused or
timed-out call is recorded on its LLM span.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path

import httpx2
from starlette.applications import Starlette

from governor_agent_worker.app import (
    CatalogMismatchError,
    PhaseRunService,
    UnknownPhaseError,
    create_app,
)
from governor_agent_worker.caller import StaticBearer, VisitCaller
from governor_agent_worker.settings import (
    AgentWorkerSettings,
    ModelResilience,
    PydanticAIRuntimeSettings,
)
from governor_core.composition import Resolver
from governor_core.decorators import CircuitBreaker, Monitoring, Timeout, decorate
from governor_core.decorators.base import Interceptor
from governor_core.errors import ConfigurationError
from governor_core.events import EventBus
from governor_core.gates import generic_gates
from governor_core.hooks import PhaseHooks, check_runtime_supports
from governor_core.lifecycle.triggers import choose_budget_exhausted_trigger
from governor_core.model_bridge import BridgeModelClient
from governor_core.model_catalog import ModelCatalog, load_model_catalog
from governor_core.ports.domain import DOMAIN_PORT, DomainPack
from governor_core.ports.model import MODEL_PORT, CallerBoundModelClient, ModelClient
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
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS, AGENTGATEWAY_MODEL_LIMIT
from governor_runtime.mcp_session import open_mcp_session
from governor_runtime.runtime import ReferenceRuntime
from governor_runtime.token_refresh import RefreshingBearer

__all__ = [
    "ResilientModels",
    "RuntimeBuilder",
    "VisitWiring",
    "build_app",
    "monitored_sessions",
    "phase_session",
    "pydantic_ai_runtime",
    "reference_runtime",
    "resilience_interceptors",
    "resilient_model",
    "visit_attributes",
    "wire",
]

_log = logging.getLogger(__name__)

type SessionOpener = Callable[[PhaseSpec], AbstractAsyncContextManager[ToolSession]]
type CallerSessionOpener = Callable[
    [PhaseSpec, VisitCaller], AbstractAsyncContextManager[ToolSession]
]
"""Opens a visit's session and sets the visit's caller credential."""

type RuntimeBuilder = Callable[
    [SessionOpener, EventBus, str, VisitCaller | None, PhaseSpec | None], AgentRuntime
]
"""Builds one visit's runtime from its session opener, its event bus, the
success trigger, the visit's caller credential (``None`` when the session
opener sets none) and its spec. The worker also builds one at startup, with
no spec, to read the capabilities the runtime declares."""


def visit_attributes(spec: PhaseSpec) -> dict[str, JsonValue]:
    """The run, phase and visit every worker span of ``spec``'s visit carries, so
    its spans can be filtered by them (and Phoenix groups them by session)."""
    return {RUN_ID: spec.run_id, PHASE: spec.phase, PhaseAttr.VISIT: spec.visit}


def resilience_interceptors(
    settings: ModelResilience,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Interceptor, Interceptor]:
    """The circuit breaker and the per-call timeout, outermost first.

    The timeout is innermost, so a call it cancels is a ``PortTimeoutError``
    the breaker counts as a failure. An open breaker refuses at once with
    ``CircuitOpenError``, which fails the visit, instead of letting every
    visit wait out the timeout on a gateway that is down. ``clock`` is the
    breaker's (monotonic seconds); inject one in tests. Build them once per
    worker, so every visit shares the breaker's state.
    """
    breaker = CircuitBreaker(
        failure_threshold=settings.breaker_failures,
        reset_after=settings.breaker_reset_seconds,
        clock=clock,
    )
    return breaker, Timeout(settings.timeout_seconds)


class ResilientModels:
    """Wraps model clients in :func:`resilience_interceptors`, built once.

    Every client :meth:`wrap` returns shares the one breaker, so a gateway
    that is down opens it for every visit. Wrap each visit's client after it
    is bound to the visit's caller, since binding returns a new client.
    """

    def __init__(
        self, settings: ModelResilience, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._interceptors = resilience_interceptors(settings, clock=clock)

    def wrap(self, model: ModelClient) -> ModelClient:
        wrapped = model
        for interceptor in reversed(self._interceptors):
            wrapped = decorate(wrapped, interceptor, port=MODEL_PORT.name, methods=("complete",))
        return wrapped


def resilient_model(
    model: ModelClient,
    settings: ModelResilience,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> ModelClient:
    """``model`` behind a per-call timeout, inside a circuit breaker of its own."""
    return ResilientModels(settings, clock=clock).wrap(model)


def reference_runtime(
    model: ModelClient,
    *,
    max_tokens: int = 4096,
    resilience: ResilientModels | None = None,
    monitor: Monitor | None = None,
) -> RuntimeBuilder:
    """The reference runtime (plan 1.5) over ``model``.

    A ``CallerBoundModelClient`` is bound to each visit's caller, so its model
    calls carry the visit's token (plan 3.3); ``resilience`` then wraps each
    visit's client, sharing one breaker across visits; and ``monitor``, given
    a spec, gives each model call an LLM span carrying the visit's run, phase
    and visit (plan 3.4), outermost.
    """

    def build(
        open_session: SessionOpener,
        bus: EventBus,
        success_trigger: str,
        caller: VisitCaller | None,
        spec: PhaseSpec | None,
    ) -> AgentRuntime:
        visit_model = model
        if caller is not None and isinstance(visit_model, CallerBoundModelClient):
            visit_model = visit_model.for_caller(caller)
        if resilience is not None:
            visit_model = resilience.wrap(visit_model)
        if monitor is not None and spec is not None:
            visit_model = decorate(
                visit_model,
                Monitoring(monitor, SpanKind.LLM, attributes=visit_attributes(spec)),
                port=MODEL_PORT.name,
                methods=("complete",),
            )
        return ReferenceRuntime(
            visit_model, open_session, bus, success_trigger=success_trigger, max_tokens=max_tokens
        )

    return build


def pydantic_ai_runtime(
    settings: PydanticAIRuntimeSettings,
    resilience: ModelResilience,
    *,
    max_tokens: int = 4096,
) -> RuntimeBuilder:
    """The Pydantic AI runtime (plans 7.1 and 7.2) on the gateway's LLM listener.

    Its model is Pydantic AI's Anthropic model, built per visit with the
    visit's phase token as its only credential (decision record 0016). The
    worker's breaker and timeout run around each model request; they are
    built here once, so every visit shares the breaker. The adapter is
    imported only when this runtime is selected, so a worker on the reference
    runtime never loads Pydantic AI.
    """
    from governor_runtime_pydantic_ai import AnthropicGateway, PydanticAIRuntime

    models = AnthropicGateway(
        str(settings.llm_url),
        verify=settings.llm_ca_bundle or True,
        max_tokens=max_tokens,
        timeout_seconds=resilience.timeout_seconds,
    )
    catalog = None if settings.model_catalog is None else _catalog(settings.model_catalog)
    shared = resilience_interceptors(resilience)

    def build(
        open_session: SessionOpener,
        bus: EventBus,
        success_trigger: str,
        caller: VisitCaller | None,
        spec: PhaseSpec | None,
    ) -> AgentRuntime:
        # Its model sends the visit's phase token itself (record 0016).
        return PydanticAIRuntime(
            models,
            open_session,
            bus,
            catalog=catalog,
            model_interceptors=shared,
            success_trigger=success_trigger,
        )

    return build


def _catalog(path: str) -> ModelCatalog:
    try:
        return load_model_catalog(Path(path))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"cannot read the model catalog {path!r}: {exc}") from exc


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
        runtime: RuntimeBuilder,
        domain: DomainPack | None,
        *,
        open_session: SessionOpener | None = None,
        caller_session: CallerSessionOpener | None = None,
        monitor: Monitor | None = None,
        success_trigger: str = "success",
        catalog_digest: str | None = None,
    ) -> None:
        """Give one of ``open_session`` and ``caller_session``. With
        ``caller_session``, which also sets the visit's :class:`VisitCaller`,
        the runtime builder gets the caller, so a ``CallerBoundModelClient``
        sends each visit's model calls with the visit's token (plan 3.3).
        ``catalog_digest`` is the model client's catalog, which every spec's
        must match."""
        if (open_session is None) == (caller_session is None):
            raise ValueError("give exactly one of open_session and caller_session")
        self._build_runtime = runtime
        self._domain = domain
        self.monitor: Monitor = monitor or NoopMonitor()
        self._caller_session = caller_session
        self._open_session = (
            monitored_sessions(open_session, self.monitor) if open_session is not None else None
        )
        self._catalog_digest = catalog_digest
        self._lifecycle = domain.lifecycle() if domain is not None else None
        self._success = (
            self._lifecycle.success_trigger if self._lifecycle is not None else success_trigger
        )

    def stuck_trigger(self, spec: PhaseSpec) -> str:
        """The trigger a stuck visit exits with: the phase's budget-exhausted trigger."""
        return self._lifecycle_trigger(spec, rejected_finish=False)

    def rejected_finish_trigger(self, spec: PhaseSpec) -> str:
        """The trigger ``RejectedFinishGate`` exits with: the domain's choice, else the stuck one."""
        return self._lifecycle_trigger(spec, rejected_finish=True)

    def _lifecycle_trigger(self, spec: PhaseSpec, *, rejected_finish: bool) -> str:
        lifecycle = self._lifecycle
        if lifecycle is None:
            return choose_budget_exhausted_trigger(
                spec.triggers, preference=(), success_trigger=self._success
            )
        try:
            if rejected_finish:
                return lifecycle.rejected_finish_trigger(spec.phase)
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
                *generic_gates(
                    self.stuck_trigger(spec),
                    finish_tool=spec.finish_tool.name,
                    rejected_finish_trigger=self.rejected_finish_trigger(spec),
                ),
                *domain_gates,
            )
        )

    def runtime(self, bus: EventBus, spec: PhaseSpec | None = None) -> AgentRuntime:
        caller_session = self._caller_session
        if caller_session is None:
            if self._open_session is None:  # unreachable: __init__ requires one of the two
                raise RuntimeError("no session opener")
            return self._build_runtime(self._open_session, bus, self._success, None, spec)
        caller = VisitCaller()

        def opener(spec: PhaseSpec) -> AbstractAsyncContextManager[ToolSession]:
            return caller_session(spec, caller)

        return self._build_runtime(
            monitored_sessions(opener, self.monitor), bus, self._success, caller, spec
        )

    def check(self) -> None:
        """Refuse to start if the runtime cannot honour the gates (architecture 7.7).

        The capabilities are the ones the selected runtime declares
        (``AgentRuntime.capabilities``), read from a runtime built for the
        purpose and never run.
        """
        domain_gates = self._domain.phase_gates() if self._domain is not None else ()
        check_runtime_supports(
            self.runtime(EventBus()).capabilities,
            PhaseHooks((*generic_gates(self._success), *domain_gates)),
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
    monitor = adapters.resolve(Registry(MONITOR_PORT), settings.monitor)
    runtime: RuntimeBuilder
    catalog_digest: str | None = None
    if isinstance(settings.runtime, PydanticAIRuntimeSettings):
        if settings.model is not None:
            _log.warning(
                "GOVERNOR_MODEL is set but not used: the pydantic-ai runtime builds its "
                "own model client on runtime.llm_url."
            )
        runtime = pydantic_ai_runtime(
            settings.runtime, settings.model_resilience, max_tokens=settings.max_tokens
        )
    else:
        assert settings.model is not None  # AgentWorkerSettings requires one for this runtime
        model = adapters.resolve(Registry(MODEL_PORT), settings.model)
        if isinstance(model, BridgeModelClient):
            catalog_digest = model.catalog.digest()
            model = model.with_limit_refusal(AGENTGATEWAY_MODEL_LIMIT)
        runtime = reference_runtime(
            model,
            max_tokens=settings.max_tokens,
            resilience=ResilientModels(settings.model_resilience),
            monitor=monitor,
        )
    domain = adapters.resolve(Registry(DOMAIN_PORT), settings.domain) if settings.domain else None
    verify: str | bool = settings.gateway_ca_bundle or True
    engine_verify: str | bool = settings.engine_ca_bundle or verify

    def open_session(
        spec: PhaseSpec, caller: VisitCaller
    ) -> AbstractAsyncContextManager[ToolSession]:
        return phase_session(spec, caller=caller, verify=verify, engine_verify=engine_verify)

    wiring = VisitWiring(
        runtime,
        domain,
        caller_session=open_session,
        monitor=monitor,
        success_trigger=settings.success_trigger,
        catalog_digest=catalog_digest,
    )
    app = build_app(wiring, keep=settings.finished_runs_kept)
    return traced_asgi(monitor, app), settings
