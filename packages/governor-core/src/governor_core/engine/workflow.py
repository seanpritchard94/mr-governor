"""The workflow engine: one run from submit to its result (plan 1.4).

Ported from GOVERNOR's ``WorkflowEngine.run`` and the start of
``runner.py``, with the data-science actions moved into the domain's
``EnginePolicy`` (architecture 7.8). The run start, in order:

1. bind and price the models (:func:`~governor_core.engine.pricing.bind_models`);
2. read the pinned tool catalog (plan 6.6), launch the domain's tool servers
   (``ToolServerLauncher``) from the image digests it approved, and open the
   engine's tool session with its engine token;
3. check the gateway lists every tool the engine role needs, and with a
   catalog token that every target's tools are exactly the catalog's, then
   run ``preflight``, which halts the run or seeds its configuration;
4. choose where to start (:func:`~governor_core.engine.checkpoints.plan_start`)
   and restore that checkpoint, skipping the keys the new run set;
5. run phase visits until the lifecycle ends or a halt.

Each visit: compare the third-party targets with the catalog again (a tool
changed after preflight stops the run), ``on_phase_start``, mint the visit's phase token (which the
worker can refresh through the engine until the visit ends,
:class:`~governor_core.engine.tokens.VisitTokens`), open the visit on every tool server (``open_visit``, the visit fence),
dispatch the :class:`PhaseSpec` to the worker (cancelling it when the
deadline passes), close the visit on every tool server (``cancel_jobs``), ``on_phase_end``,
the advisory transition check (plan 5.5, which flags the phase span and
blocks nothing), close the phase span, then the state machine: open findings, stagnation,
the transition, the backtrack cap and pruning, the checkpoint commit and
``should_halt``. ``finalize`` builds the domain's outcome. Every policy hook
runs through :func:`~governor_core.engine_tools.run_policy_hook`, and every
engine tool call goes through the facade, so a denial fails the run.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import HttpUrl, SecretStr, ValidationError

from governor_core.budget import BudgetDimension, utc_now
from governor_core.engine.backfill import HistoryImporter
from governor_core.engine.backtrack import BacktrackCap, BacktrackLimitError
from governor_core.engine.checkpoints import (
    CHECKPOINT_INDEX_ENTRY,
    Boundary,
    CheckpointIndex,
    CheckpointRef,
    StartKind,
    StartPoint,
    is_checkpoint_name,
    plan_prune,
    plan_start,
)
from governor_core.engine.dispatch import PhaseDispatcher
from governor_core.engine.memory import EngineMemory, Priming
from governor_core.engine.outbox import MemoryOutbox, MemoryPublisher, memory_seq_base
from governor_core.engine.pricing import bind_models
from governor_core.engine.profile import (
    CANCEL_JOBS,
    LOAD_CHECKPOINT,
    OPEN_VISIT,
    SAVE_CHECKPOINT,
    EngineProfile,
    control_plane_tools,
)
from governor_core.engine.progress import (
    PLATEAU_CEILING,
    Progress,
    StagnationRule,
    StagnationTracker,
)
from governor_core.engine.prompting import (
    OpenFinding,
    attempt_sections,
    directive_sections,
    finding_sections,
    finish_tool_spec,
)
from governor_core.engine.provenance import NoProvenance, ProvenanceRegistrar, trusted_texts
from governor_core.engine.run import (
    CANCELLED,
    FAILED,
    INVALID_TRANSITION,
    LOOP_GUARD,
    MAX_ITERATIONS,
    TERMINAL_SUCCESS,
    RunRequest,
    RunResult,
)
from governor_core.engine.tokens import VisitTokens, engine_subject, phase_sub
from governor_core.engine.transition_check import (
    TransitionCheck,
    TransitionVerdict,
    TransitionVisit,
)
from governor_core.engine.transitions import InvalidTransitionError, resolve_transition
from governor_core.engine_policy import (
    FinalizeContext,
    Halt,
    HaltContext,
    PhaseEnd,
    PhaseEndContext,
    PhaseEndResult,
    PhaseStartContext,
    PreflightContext,
    PreflightResult,
    VisitRecord,
    resolve_phase_end,
)
from governor_core.engine_tools import (
    DenialLedger,
    EngineTools,
    check_declared_tools,
    ensure_no_denials,
    run_policy_hook,
    verify_declared_tools,
)
from governor_core.errors import ConfigurationError
from governor_core.events import (
    EventBus,
    Origin,
    PhaseFinished,
    PhaseStarted,
    RunFinished,
    ToolCalled,
)
from governor_core.lifecycle.loader import EngineGrants, ResolvedLifecycle, resolve_lifecycle
from governor_core.memory import MEMORY_TARGET, MemoryScope, check_scope_domain, is_memory_tool
from governor_core.memory_import import HistoryReader
from governor_core.memory_policy import PhaseMemoryContext, RunMemoryContext
from governor_core.model_catalog import ModelCatalog
from governor_core.output_guard import OutputGuardReport, OutputScreen
from governor_core.policy.model import RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.policy.pinned import (
    CatalogDriftError,
    PinnedCatalog,
    PinnedCatalogSource,
    TargetSource,
)
from governor_core.ports.call_log import CallLog
from governor_core.ports.credentials import CredentialIssuer, IssuedToken
from governor_core.ports.guard import Guard
from governor_core.ports.launcher import LaunchedTarget, LaunchRequest, ToolServerLauncher
from governor_core.ports.monitor import Monitor, Span, SpanKind
from governor_core.ports.run_store import (
    EntryNotFoundError,
    RunStore,
    RunStoreError,
    StoredRef,
    StoreTree,
)
from governor_core.ports.runtime import PhaseOutcome, PhaseSpec
from governor_core.ports.tools import ToolSession, qualified_name
from governor_core.telemetry import (
    RUN_SPAN_NAME,
    OutcomeTelemetry,
    PhaseAttr,
    RunAttr,
    phase_end_telemetry,
    phase_span_name,
    phase_start_telemetry,
    record_phase_end,
    record_phase_start,
    run_end_attributes,
    run_start_attributes,
)
from governor_core.telemetry import OpenFinding as FindingView
from governor_core.types.cost import Cost
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject, JsonValue
from governor_core.types.messages import Section, Source
from governor_core.types.tools import ToolSpec

if TYPE_CHECKING:
    # Annotation only: ports.domain imports engine.profile, which loads this package.
    from governor_core.ports.domain import DomainPack

__all__ = [
    "DEFAULT_MAX_ITERATIONS",
    "SUMMARY_ENTRY",
    "ToolSessionFactory",
    "WorkflowEngine",
    "resolve_domain",
]

_log = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 50
"""GOVERNOR's ``MAX_ITERATIONS``: phase visits per run."""

INSPECTION_TOKEN_TTL = timedelta(minutes=15)
"""The engine token of an import's inspection instance (plan 4.6): its launches and preflight."""
SUMMARY_ENTRY = "summary.json"
DENIALS_ENTRY = "denials.json"


@runtime_checkable
class ToolSessionFactory(Protocol):
    """Opens a ``ToolSession`` to a gateway endpoint with a bearer token."""

    def open(
        self, endpoint: HttpUrl, token: SecretStr
    ) -> AbstractAsyncContextManager[ToolSession]: ...


type Sleep = Callable[[float], Awaitable[None]]


def _phase_end(context: PhaseEndContext, result: PhaseEndResult) -> PhaseEnd:
    """Apply the overrides. A visit's own undeclared trigger is kept, so the
    state machine ends the run with ``invalid_transition``, as GOVERNOR did;
    an override that names an undeclared trigger fails the run."""
    if result.trigger is None and context.trigger not in context.triggers:
        widened = replace(context, triggers=(*context.triggers, context.trigger))
        return resolve_phase_end(widened, result)
    return resolve_phase_end(context, result)


def _verdict_attributes(verdict: TransitionVerdict) -> dict[str, JsonValue]:
    """The phase span's ``governor.phase.transition_check*`` attributes for ``verdict``."""
    attributes: dict[str, JsonValue] = {
        PhaseAttr.TRANSITION_CHECK: "flag" if verdict.flagged else "proceed",
        PhaseAttr.TRANSITION_CHECK_FLAGS: list(verdict.flags),
        PhaseAttr.TRANSITION_CHECK_JUSTIFIED_OUTCOME: verdict.justified.outcome.value,
        PhaseAttr.TRANSITION_CHECK_JUSTIFIED_SOURCE: verdict.justified.source,
    }
    if verdict.justified.risk is not None:
        attributes[PhaseAttr.TRANSITION_CHECK_JUSTIFIED_RISK] = verdict.justified.risk
    applied = verdict.directive_applied
    if applied is not None:
        attributes[PhaseAttr.TRANSITION_CHECK_DIRECTIVE_OUTCOME] = applied.outcome.value
        attributes[PhaseAttr.TRANSITION_CHECK_DIRECTIVE_SOURCE] = applied.source
        if applied.risk is not None:
            attributes[PhaseAttr.TRANSITION_CHECK_DIRECTIVE_RISK] = applied.risk
    return attributes


def resolve_domain(domain: DomainPack) -> ResolvedLifecycle:
    """The domain's lifecycle resolved as the engine runs it.

    The engine role gets the core's control-plane tools for the domain's
    tool servers and the tools its ``EnginePolicy`` declares. The policy
    compiler and the fake gateway must compile the same policy.
    """
    schema = domain.lifecycle()
    profile = domain.engine_profile()
    return resolve_lifecycle(
        schema,
        catalog=profile.tool_catalog,
        goal_tools=domain.goal_tool_lists(schema),
        engine=EngineGrants(
            control_plane=control_plane_tools(profile),
            declared=domain.engine_policy().declared_tools,
        ),
    )


def shared_targets(resolved: ResolvedLifecycle, profile: EngineProfile) -> frozenset[str]:
    """The targets the domain's roles call that the engine does not launch.

    The deployment runs them (a third-party server, memory-service); each
    launch names them so the launcher joins only the shared targets this
    domain uses to the run's endpoint (decision record 0026, leak 2).
    """
    named = {tool.target for role in resolved.policy.roles.values() for tool in role.tools}
    return frozenset(named - set(profile.tool_servers))


class _Cancelled(Exception):
    """The run API cancelled the run."""


@dataclass(slots=True)
class _Visit:
    record: VisitRecord
    tools_called: frozenset[str]
    score: Progress | None


@dataclass(slots=True)
class _RunState:
    """What the run knows while it runs."""

    request: RunRequest
    started_at: datetime
    ledger: DenialLedger = field(default_factory=DenialLedger)
    launched: list[LaunchedTarget] = field(default_factory=list)
    catalog: PinnedCatalog | None = None
    """The pinned tool catalog, read at the start of the run."""
    goal: str | None = None
    fingerprint: str | None = None
    memory_scope: MemoryScope | None = None
    memory_seq: int = 0
    """The ``seq`` of the run's next memory (its idempotency key's last part).

    It starts at the attempt's start time in microseconds, so a run id
    submitted again (a resume) never reuses an earlier attempt's keys, which
    the outbox and memory-service would both take as already written.
    """
    start: StartPoint | None = None
    others: dict[str, CheckpointIndex] = field(default_factory=dict)
    """Other runs' checkpoint indexes, read at the start and kept current by pruning."""
    finished: frozenset[str] = frozenset()
    """The other runs that have ended (their summary is written)."""
    all_indexes_read: bool = True
    """False when another run's index could not be read: nothing is pruned across runs."""
    index: CheckpointIndex | None = None
    """The run's last committed index."""
    committed: list[Boundary] = field(default_factory=list)
    committed_tools: list[frozenset[str]] = field(default_factory=list)
    attempts: list[VisitRecord] = field(default_factory=list)
    history: list[VisitRecord] = field(default_factory=list)
    findings: list[OpenFinding] = field(default_factory=list)
    phases_visited: list[str] = field(default_factory=list)
    tool_events: list[ToolCalled] = field(default_factory=list)
    """Every visit's tool events in this process, pruned visits included."""
    backtracks: int = 0
    tool_calls: int = 0
    cost: Cost = field(default_factory=Cost)
    termination: str | None = None
    detail: JsonObject = field(default_factory=dict)
    error: str | None = None
    domain_outcome: JsonObject = field(default_factory=dict)
    outputs: OutputGuardReport | None = None


class WorkflowEngine:
    """Runs one run at a time for one domain. Dependencies arrive through the constructor."""

    def __init__(
        self,
        *,
        domain: DomainPack,
        dispatcher: PhaseDispatcher,
        launcher: ToolServerLauncher,
        sessions: ToolSessionFactory,
        issuer: CredentialIssuer,
        call_log: CallLog,
        run_store: RunStore,
        pricing: ModelCatalog,
        monitor: Monitor,
        bus: EventBus,
        catalog: PinnedCatalogSource,
        # G6 (plan 6.5): required, as every guard port is; there is no off mode.
        output_guard: Guard,
        default_models: Mapping[str, str] | None = None,
        gateway_mcp_url: HttpUrl | None = None,
        refresh_url: HttpUrl | None = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        token_ttl: timedelta = timedelta(minutes=5),
        # token_ttl is a phase token's lifetime; the worker refreshes it at
        # refresh_url (the engine's refresh endpoint) until the visit ends.
        engine_token_ttl: timedelta = timedelta(hours=12),
        transition_check: TransitionCheck | None = None,
        outbox: MemoryOutbox | None = None,
        # The outbox's facts are delivered on gateway_mcp_url (the shared
        # /mcp endpoint, which outlives each run's); without an outbox the
        # engine still primes, but distills and writes nothing (plan 4.3).
        provenance: ProvenanceRegistrar | None = None,
        clock: Callable[[], datetime] = utc_now,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._domain = domain
        self._policy = domain.engine_policy()
        self._outcome_telemetry: OutcomeTelemetry = domain.outcome_telemetry()
        self._profile: EngineProfile = domain.engine_profile()
        self._schema = domain.lifecycle()
        self._control_plane = control_plane_tools(self._profile)
        self._resolved: ResolvedLifecycle = resolve_domain(domain)
        self._shared_targets = shared_targets(self._resolved, self._profile)
        engine_roles = [
            r.name for r in self._resolved.policy.roles.values() if r.kind is RoleKind.ENGINE
        ]
        if len(engine_roles) != 1:
            raise ConfigurationError(
                f"the lifecycle must declare exactly one engine role, found {engine_roles}"
            )
        self._engine_role = engine_roles[0]
        try:
            check_scope_domain(domain.name)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        # The agent roles' tools; the engine role's are checked with the engine token.
        # Memory tools fail open (plan 4.4): the gateway drops memory-service
        # from a session while it is down, so they are checked but never
        # required.
        role_tools: frozenset[QualifiedTool] = frozenset().union(
            *(r.tools for r in self._resolved.policy.roles.values() if r.kind is RoleKind.AGENT)
        )
        self._role_memory_tools = frozenset(t for t in role_tools if is_memory_tool(t))
        self._role_tools = role_tools - self._role_memory_tools
        self._engine_role_tools: frozenset[QualifiedTool] = frozenset().union(
            *(r.tools for r in self._resolved.policy.roles.values() if r.kind is RoleKind.ENGINE)
        )
        if not self._profile.tool_servers and gateway_mcp_url is None:
            raise ConfigurationError("the domain launches no tool server; set a gateway MCP URL")
        for phase in self._schema.phases:
            self._profile.prompt_text(phase.prompt)
        phase_ids = {p.id for p in self._schema.phases}
        for goal, overrides in self._profile.goal_prompts.items():
            unknown = sorted(set(overrides) - phase_ids)
            if unknown:
                raise ConfigurationError(
                    f"goal {goal!r} overrides prompts of unknown phases {unknown}"
                )
        unknown_briefs = sorted(set(self._profile.phase_briefs) - phase_ids)
        if unknown_briefs:
            raise ConfigurationError(f"phase briefs name unknown phases {unknown_briefs}")
        self._transition_check = transition_check
        self._dispatcher = dispatcher
        self._launcher = launcher
        self._sessions = sessions
        self._tokens = VisitTokens(issuer, call_log, ttl=token_ttl, clock=clock)
        self._refresh_url = refresh_url
        self._store = run_store
        self._pricing = pricing
        self._monitor = monitor
        self._bus = bus
        self._catalog = catalog
        self._default_models = dict(default_models or {})
        self._gateway_mcp_url = gateway_mcp_url
        self._max_iterations = max_iterations
        self._engine_token_ttl = engine_token_ttl
        self._provenance: ProvenanceRegistrar = provenance or NoProvenance()
        # G6 (plan 6.5): the domain says what to screen, the guard decides.
        self._outputs = OutputScreen(output_guard, run_store, domain.output_guard())
        self._clock = clock
        self._sleep = sleep
        signal = self._profile.progress_signal
        self._stagnation = signal.stagnation if signal is not None else StagnationRule()
        self._publisher: MemoryPublisher | None = None
        if outbox is not None:
            if gateway_mcp_url is None:
                raise ConfigurationError(
                    "the memory outbox delivers on the gateway's shared MCP endpoint; "
                    "set a gateway MCP URL"
                )
            self._publisher = MemoryPublisher(
                outbox, self._tokens, sessions, gateway_mcp_url, clock=clock, sleep=sleep
            )
        self._memory = EngineMemory(
            policy=domain.memory_policy(),
            domain=domain.name,
            role=self._engine_role,
            tokens=self._tokens,
            sessions=sessions,
            outbox=outbox,
            publisher=self._publisher,
            clock=clock,
        )
        reader = domain.memory_policy()
        self._importer: HistoryImporter | None = (
            HistoryImporter(reader=reader, inspect=self.inspect, memory=self._memory, clock=clock)
            if outbox is not None and isinstance(reader, HistoryReader)
            else None
        )

    @property
    def lifecycle(self) -> ResolvedLifecycle:
        return self._resolved

    @property
    def tokens(self) -> VisitTokens:
        """The engine's tokens; the refresh endpoint renews phase tokens through it."""
        return self._tokens

    @property
    def memory_publisher(self) -> MemoryPublisher | None:
        """The outbox's publisher, which the service runs in the background; ``None`` without an outbox."""
        return self._publisher

    async def list_shared_tools(self) -> tuple[ToolSpec, ...]:
        """Every tool the gateway's shared endpoint lists, for catalog approval (plan 6.6).

        ``mrg catalog approve`` asks for this to pin the targets the engine
        does not launch. It lists with a catalog token for a fresh run id that
        names no run, so the token reaches no run's endpoint. Without a
        shared endpoint (``gateway_mcp_url``) it raises
        :class:`ConfigurationError`: an empty answer would read as "no live
        targets" and make approval drop every approved one.
        """
        if self._gateway_mcp_url is None:
            raise ConfigurationError(
                "the engine has no shared gateway endpoint (GOVERNOR_GATEWAY_MCP_URL) to list"
            )
        token = await self._tokens.catalog_token(run_id=f"mrg-catalog-{secrets.token_hex(16)}")
        async with self._sessions.open(self._gateway_mcp_url, token.token) as session:
            return await session.list_tools()

    # ----- the run ---------------------------------------------------------------

    async def run(self, request: RunRequest, cancel: asyncio.Event | None = None) -> RunResult:
        """Run ``request`` to its end. Never raises for a failed run: see ``RunResult.error``.

        Setting ``cancel`` stops the run at the next step; a running visit
        is cancelled on the worker and closed first.
        """
        cancel = cancel or asyncio.Event()
        started = self._clock()
        state = _RunState(request=request, started_at=started, memory_seq=memory_seq_base(started))
        with self._monitor.span(
            RUN_SPAN_NAME, SpanKind.RUN, attributes=run_start_attributes(request.run_id)
        ) as span:
            try:
                await self._run(state, cancel)
            except _Cancelled:
                state.termination = CANCELLED
            except Exception as exc:
                _log.exception("Run %s failed", request.run_id)
                state.termination = FAILED
                state.error = f"{type(exc).__name__}: {exc}"
                span.record_error(exc)
            finally:
                # However the run ended, none of its visits' tokens renews again.
                self._tokens.close_run(request.run_id)
                await self._remove_targets(state)
            # G6, before the result, the span and the records carry the outputs.
            await self._guard_outputs(state)
            result = self._result(state)
            self._record_run_end(span, result)
        try:
            await self._write_records(result)
        except Exception as exc:
            # The result still reaches the caller and the bus, saying the records are lost.
            _log.exception("Could not write the records of run %s", request.run_id)
            result = result.model_copy(update={"records_error": f"{type(exc).__name__}: {exc}"})
        try:
            # Its final index is durable now, so older runs' copies of what it committed can go.
            await self._prune_checkpoints(state, across_runs=True)
        except Exception:
            # Pruning only frees disk; the run's result stands.
            _log.exception("Could not prune after run %s", request.run_id)
        self._bus.publish(
            RunFinished(
                run_id=request.run_id,
                origin=Origin.ENGINE,
                occurred_at=self._clock(),
                termination_reason=result.termination_reason,
                cost=result.cost,
            )
        )
        return result

    async def _run(self, state: _RunState, cancel: asyncio.Event) -> None:
        request = state.request
        # G6: a resumed run's earlier clearance does not cover what this run writes.
        await self._outputs.reset(request.run_id)
        models = bind_models(
            self._schema, request.models, self._pricing, defaults=self._default_models
        )
        # Minted before preflight, which finds the dataset's fingerprint, so it
        # carries no memory scope yet (review queue, Phase 2.1). Minted before
        # the launches too: it is the run's own token in their readiness probe.
        token = await self._tokens.engine_token(
            run_id=request.run_id,
            role=self._engine_role,
            mem_scope=None,
            ttl=self._engine_token_ttl,
        )
        catalog = state.catalog = await self._pinned_catalog()
        endpoint = await self._launch(
            request.run_id, request.launch_options, token, catalog, state.launched, cancel
        )
        async with AsyncExitStack() as stack:
            session = await stack.enter_async_context(self._sessions.open(endpoint, token.token))
            tools = EngineTools(session, state.ledger, clock=self._clock)
            await verify_declared_tools(session, self._policy.declared_tools | self._control_plane)
            await self._verify_catalog(request.run_id, endpoint, catalog)
            self._check_cancel(cancel)
            preflight = await run_policy_hook(
                state.ledger,
                "preflight",
                lambda: self._policy.preflight(
                    PreflightContext(request.run_id, tools, request.parameters)
                ),
            )
            if isinstance(preflight, Halt):
                state.termination = preflight.reason
                state.detail = dict(preflight.detail)
                return
            state.goal, state.fingerprint = preflight.goal, preflight.fingerprint
            state.memory_scope = preflight.memory_scope
            await self._start(state, tools)
            try:
                await self._visits(state, tools, endpoint, models, cancel)
            finally:
                if state.termination not in (None, CANCELLED):
                    termination = state.termination
                    state.domain_outcome = await run_policy_hook(
                        state.ledger,
                        "finalize",
                        lambda: self._policy.finalize(
                            FinalizeContext(
                                request.run_id,
                                tuple(state.history),
                                tools,
                                termination,
                                tuple(state.tool_events),
                            )
                        ),
                    )
                    state.memory_seq = await self._memory.remember_run(
                        RunMemoryContext(
                            run_id=request.run_id,
                            goal=state.goal,
                            termination_reason=termination,
                            history=tuple(state.history),
                            domain_outcome=state.domain_outcome,
                            tool_events=tuple(state.tool_events),
                        ),
                        state.memory_scope,
                        state.memory_seq,
                    )

    def check_catalog(self, catalog: PinnedCatalog) -> None:
        """Raise :class:`ConfigurationError` unless ``catalog`` can serve this domain's runs:
        it approves every tool a role names and an image for every tool server.

        Every run checks the catalog it reads; the composition root checks it
        once at start too, so a catalog for another domain stops the engine.
        """
        unapproved = catalog.unapproved(
            self._role_tools | self._role_memory_tools,
            self._engine_role_tools,
            launched=self._profile.tool_servers,
        )
        if unapproved:
            raise ConfigurationError(
                "roles name tools the pinned catalog does not approve: "
                + ", ".join(sorted(str(t) for t in unapproved))
            )
        for target in self._profile.tool_servers:
            catalog.image(target)

    async def _pinned_catalog(self) -> PinnedCatalog:
        """The pinned catalog (plan 6.6), read again for every run, so a re-approval
        needs no engine restart."""
        catalog = await self._catalog.load()
        self.check_catalog(catalog)
        return catalog

    async def _verify_catalog(self, run_id: str, endpoint: HttpUrl, pinned: PinnedCatalog) -> None:
        """Fail the run unless the gateway lists exactly the pinned catalog (plans 2.4, 6.6).

        The engine token lists only the engine role's tools; a short-lived
        catalog token lists every tool the run's endpoint serves, so a tool a
        phase's role names but no live server offers stops the run here,
        before the first paid call, rather than as a denial mid-visit. The
        same listing is compared with the catalog for every target, launched
        or not: a tool added, removed or changed since approval stops the run.
        One catalog may approve the images of several domains; only this
        domain's are expected on its runs' endpoints.
        """
        catalog = await self._tokens.catalog_token(run_id=run_id)
        async with self._sessions.open(endpoint, catalog.token) as session:
            listing = await session.list_tools()
        unlisted = check_declared_tools(
            listing,
            self._role_tools,
            after="preflight catalog listing",
            optional=self._role_memory_tools,
        )
        if unlisted:
            _log.warning(
                "Run %s: memory is unavailable, so agents start without %s (it fails open)",
                run_id,
                ", ".join(sorted(str(t) for t in unlisted)),
            )
        # Every listed target, and every target this domain's runs should
        # see: the images it launches and the live targets it calls (its
        # shared targets, decision record 0026). Another domain's image or
        # live target is not on this run's endpoint, so its absence is no
        # drift. memory-service fails open (plan 4.4): while it is down the
        # gateway lists none of its tools, which is no drift either; whatever
        # it does list is compared.
        listed = {qualified_name(spec.name).target for spec in listing}
        compared = (
            listed
            | {
                n
                for n, t in pinned.targets.items()
                if t.source is TargetSource.LIVE and n in self._shared_targets
            }
            | set(self._profile.tool_servers)
        )
        if MEMORY_TARGET not in listed:
            compared.discard(MEMORY_TARGET)
        drift = pinned.drift(listing, targets=compared)
        if drift:
            raise CatalogDriftError(drift, after="preflight")

    async def _recheck_third_party(self, state: _RunState, endpoint: HttpUrl, visit: int) -> None:
        """Compare the third-party targets with the catalog again (architecture 7.2).

        A third-party server that changes a tool after preflight stops the
        run at the next visit. The check reads the engine's own listing, not
        the worker's: a server that answers the two differently is not caught
        here, only by a comparison at the gateway (the guard-service MCP
        hook, review queue 6.6 item 13).
        """
        pinned = state.catalog
        if pinned is None or not pinned.third_party():
            return
        catalog = await self._tokens.catalog_token(run_id=state.request.run_id)
        async with self._sessions.open(endpoint, catalog.token) as session:
            listing = await session.list_tools()
        # The third-party targets on this run's endpoint: those its domain
        # launches or calls, and any it lists. Another domain's are not
        # joined to it, so their absence is no drift (decision record 0026).
        listed = {qualified_name(spec.name).target for spec in listing}
        expected = set(self._profile.tool_servers) | self._shared_targets | listed
        drift = pinned.drift(listing, targets=pinned.third_party() & expected)
        if drift:
            raise CatalogDriftError(drift, after=f"the start of visit {visit}")

    async def _launch(
        self,
        run_id: str,
        options: JsonObject,
        token: IssuedToken,
        catalog: PinnedCatalog,
        launched: list[LaunchedTarget],
        cancel: asyncio.Event,
    ) -> HttpUrl:
        """Launch the domain's tool servers for ``run_id`` into ``launched``, each from
        the image ``catalog`` approves (plan 6.6); the endpoint to call.

        Each target joins ``launched`` as soon as it is up, so the caller
        removes every one that started, whatever fails after.
        """
        for target in self._profile.tool_servers:
            self._check_cancel(cancel)
            launched.append(
                await self._launcher.launch(
                    LaunchRequest(
                        run_id=run_id,
                        target=target,
                        image=catalog.image(target),
                        options=options,
                        probe=await self._tokens.probe(token),
                        shared_targets=self._shared_targets,
                    )
                )
            )
        endpoint = launched[0].endpoint if launched else self._gateway_mcp_url
        assert endpoint is not None  # checked in __init__
        return endpoint

    # ----- backfill (plan 4.6) -------------------------------------------------------

    @property
    def history_importer(self) -> HistoryImporter | None:
        """Imports of another system's runs; ``None`` without an outbox or a history reader."""
        return self._importer

    async def inspect(
        self, run_id: str, launch_options: JsonObject, parameters: JsonObject
    ) -> PreflightResult:
        """The domain's preflight on a fresh instance of its tool servers, which is then removed.

        It starts as a run does (an engine token, the launches from the
        pinned catalog's images with their readiness probe, the engine's tool
        listing and its comparison with the catalog) and stops after
        preflight: no phase runs and no record is written. A denial or drift
        during preflight raises, as in a run.
        """
        token = await self._tokens.engine_token(
            run_id=run_id, role=self._engine_role, mem_scope=None, ttl=INSPECTION_TOKEN_TTL
        )
        launched: list[LaunchedTarget] = []
        ledger = DenialLedger()
        try:
            catalog = await self._pinned_catalog()
            endpoint = await self._launch(
                run_id, launch_options, token, catalog, launched, asyncio.Event()
            )
            async with self._sessions.open(endpoint, token.token) as session:
                await verify_declared_tools(
                    session, self._policy.declared_tools | self._control_plane
                )
                await self._verify_catalog(run_id, endpoint, catalog)
                tools = EngineTools(session, ledger, clock=self._clock)
                return await run_policy_hook(
                    ledger,
                    "preflight",
                    lambda: self._policy.preflight(PreflightContext(run_id, tools, parameters)),
                )
        finally:
            self._tokens.close_run(run_id)
            await self._remove(launched)

    def _check_cancel(self, cancel: asyncio.Event) -> None:
        if cancel.is_set():
            raise _Cancelled

    # ----- start: resume, restart or fresh -----------------------------------------

    async def _start(self, state: _RunState, tools: EngineTools) -> None:
        request = state.request
        checkpointed = self._profile.checkpoint_target is not None
        if checkpointed:
            state.others, state.finished, state.all_indexes_read = await self._indexes(
                request.run_id
            )
        candidates = list(state.others.values())
        start = plan_start(
            self._schema,
            candidates,
            fingerprint=state.fingerprint if checkpointed else None,
            goal=state.goal,
            resume=request.resume,
            restart_from=request.restart_from,
        )
        if start.restore is not None and not await self._restore(state, tools, start.restore):
            if start.kind is StartKind.RESTART:
                raise RuntimeError(f"checkpoint restore failed for the restart from {start.phase}")
            start = StartPoint(
                StartKind.FRESH,
                self._schema.initial_phase,
                source_run=start.source_run,
                note="Checkpoint restore failed. Starting fresh.",
            )
        if start.note:
            _log.info("Run %s: %s", request.run_id, start.note)
        state.start = start
        state.committed = list(start.committed)
        state.committed_tools = [frozenset() for _ in start.committed]
        state.attempts = list(start.attempts)
        state.history = sorted(
            [*start.attempts, *(b.record for b in start.committed)], key=lambda r: r.ended_at
        )

    async def _indexes(
        self, run_id: str
    ) -> tuple[dict[str, CheckpointIndex], frozenset[str], bool]:
        """Every other run's checkpoint index, which of those runs have ended, and
        whether every index could be read.

        An index that cannot be read is skipped, as a run with none is, so one
        damaged run never stops later runs from starting.
        """
        found: dict[str, CheckpointIndex] = {}
        finished: set[str] = set()
        complete = True
        for other in await self._store.runs(StoreTree.RECORDS):
            if other == run_id:
                continue
            ref = StoredRef(run_id=other, tree=StoreTree.RECORDS, name=CHECKPOINT_INDEX_ENTRY)
            try:
                index = CheckpointIndex.model_validate_json(await self._store.read(ref))
                if index.run_id != other:
                    raise ValueError(f"the index names run {index.run_id}")
                entries = await self._store.list(other, StoreTree.RECORDS, SUMMARY_ENTRY)
            except EntryNotFoundError:
                continue
            except (RunStoreError, ValueError) as exc:  # ValidationError is a ValueError
                _log.warning("Ignoring the unreadable checkpoint index of run %s: %s", other, exc)
                complete = False
                continue
            found[other] = index
            if any(entry.name == SUMMARY_ENTRY for entry in entries):
                finished.add(other)
        return found, frozenset(finished), complete

    async def _restore(self, state: _RunState, tools: EngineTools, ref: CheckpointRef) -> bool:
        target = self._profile.checkpoint_target
        assert target is not None
        result = await tools.call(
            QualifiedTool(target=target, tool=LOAD_CHECKPOINT),
            {
                "run_id": ref.run_id,
                "name": ref.name,
                "sha256": ref.sha256,
                "skip_keys": list[JsonValue](sorted(self._profile.restore_skip_keys)),
            },
        )
        ensure_no_denials(state.ledger, after=LOAD_CHECKPOINT)
        if result.is_error:
            _log.warning("Checkpoint restore failed: %s", result.text[:300])
            return False
        return True

    # ----- visits ------------------------------------------------------------------

    async def _visits(
        self,
        state: _RunState,
        tools: EngineTools,
        endpoint: HttpUrl,
        models: Mapping[str, str],
        cancel: asyncio.Event,
    ) -> None:
        assert state.start is not None
        cap = BacktrackCap(self._schema.max_backtracks)
        tracker = StagnationTracker(self._stagnation)
        phase = state.start.phase
        inbound: BacktrackDirective | None = None
        origin: str | None = None
        for visit in range(self._max_iterations):
            self._check_cancel(cancel)
            state.phases_visited.append(phase)
            directive, inbound = inbound, None
            done = await self._visit(
                state, tools, endpoint, models, phase, visit, directive, origin, cancel
            )
            origin = phase
            record = done.record
            state.history.append(record)
            state.tool_calls += record.outcome.stats.tool_calls
            state.cost = state.cost + record.outcome.cost
            # The visit's lifecycle position, kept before a backtrack prunes
            # the boundaries, so its checkpoint is named for where it ran.
            position = len(state.committed)
            state.committed.append(Boundary(phase_index=position, record=record, checkpoint=None))
            state.committed_tools.append(done.tools_called)
            self._update_findings(state, record)

            halt = tracker.observe(done.score, record.trigger)
            target: str | None = None
            try:
                target = resolve_transition(self._schema.get_phase(phase), record.trigger)
            except InvalidTransitionError:
                state.termination = INVALID_TRANSITION
                _log.warning("Phase %s has no transition for %r", phase, record.trigger)
            if halt is not None:
                state.termination = halt
            elif state.termination is None:
                if target is None:
                    state.termination = TERMINAL_SUCCESS
                elif target == phase or target in [b.phase for b in state.committed[:-1]]:
                    # A self-loop (another pass of the same phase) is a backtrack too:
                    # it carries its directive and counts against the cap.
                    if record.directive is not None:
                        inbound = self._directive_for(state, target, record.directive)
                    try:
                        cap.record(phase, target)
                    except BacktrackLimitError as exc:
                        state.termination = PLATEAU_CEILING if tracker.at_ceiling() else LOOP_GUARD
                        state.detail = {"from": exc.from_phase, "to": exc.to_phase}
                    else:
                        state.backtracks += 1
                        self._prune(state, target)
            next_phase = None if state.termination == INVALID_TRANSITION else target
            await self._commit(state, tools, record, position, next_phase)
            if state.termination is not None:
                return
            stop = self._policy.should_halt(
                HaltContext(state.request.run_id, tuple(state.history), record.trigger)
            )
            if stop is not None:
                state.termination = stop.reason
                state.detail = dict(stop.detail)
                return
            assert target is not None
            phase = target
        state.termination = MAX_ITERATIONS

    def _directive_for(
        self, state: _RunState, target: str, directive: BacktrackDirective
    ) -> BacktrackDirective:
        """The directive as the phase it re-enters can honour it (decision record 0027).

        A required tool the target phase's role cannot call (a tool of another
        phase, or a name that is no tool at all) could never be called, so the
        runtime would reject the visit's every success and the visit could not
        finish. The engine cuts such tools before the visit starts and logs them.
        """
        role = self._resolved.phase_role(target, state.goal)
        fitted = directive.required_within(self._resolved.role(role).tools)
        if fitted is not directive:
            dropped = sorted(str(t) for t in directive.required_tools - fitted.required_tools)
            _log.warning(
                "Run %s: the directive for %s requires tools that phase cannot call; "
                "dropped them: %s",
                state.request.run_id,
                target,
                dropped,
            )
        return fitted

    def _update_findings(self, state: _RunState, record: VisitRecord) -> None:
        directive = record.directive
        if (
            record.trigger == self._schema.success_trigger
            and directive is not None
            and directive.required_tools
        ):
            state.findings.append(
                OpenFinding(directive, record.phase, origin_index=len(state.committed) - 1)
            )
        called = frozenset().union(*state.committed_tools)
        state.findings = [
            f
            for f in state.findings
            if not all(str(t) in called for t in f.directive.required_tools)
        ]

    def _prune(self, state: _RunState, target: str) -> None:
        index = next(i for i, b in enumerate(state.committed) if b.phase == target)
        state.attempts.extend(b.record for b in state.committed[index:])
        del state.committed[index:]
        del state.committed_tools[index:]
        state.findings = [f for f in state.findings if f.origin_index < index]

    async def _visit(
        self,
        state: _RunState,
        tools: EngineTools,
        endpoint: HttpUrl,
        models: Mapping[str, str],
        phase: str,
        visit: int,
        inbound: BacktrackDirective | None,
        inbound_origin: str | None,
        cancel: asyncio.Event,
    ) -> _Visit:
        run_id = state.request.run_id
        await self._recheck_third_party(state, endpoint, visit)
        phase_def = self._schema.get_phase(phase)
        budgets = self._schema.phase_budgets(phase)
        opened = self._clock()
        deadline = (
            opened + timedelta(seconds=budgets.deadline_seconds)
            if budgets.deadline_seconds is not None
            else None
        )
        start = await run_policy_hook(
            state.ledger,
            "on_phase_start",
            lambda: self._policy.on_phase_start(
                PhaseStartContext(run_id, phase, visit, inbound, tuple(state.history), tools)
            ),
        )
        # Priming recalls on the shared endpoint when there is one, as the
        # outbox writes: memory-service is not a target of the run's own
        # endpoint, so an outage of it cannot fail the run's tool calls (the
        # gateway answers 500 for a whole endpoint when one target is down).
        priming: Priming = await self._memory.prime(
            run_id=run_id,
            endpoint=self._gateway_mcp_url or endpoint,
            phase=phase,
            goal=state.goal,
            scope=state.memory_scope,
        )
        system: tuple[Section, ...] = (
            Section(
                text=self._profile.prompt_text(
                    self._profile.phase_prompt_name(phase, phase_def.prompt, state.goal)
                ),
                source=Source.INSTRUCTION,
                key="prompt",
            ),
            *(directive_sections(inbound) if inbound is not None else ()),
            *finding_sections(state.findings),
            *attempt_sections(phase, state.attempts),
            *start.sections,
            # Last, and framed as data: what earlier runs learned (plan 4.3).
            *priming.sections,
        )
        sub = phase_sub(run_id, visit)
        role = self._resolved.phase_role(phase, state.goal)
        token = await self._tokens.open(
            run_id=run_id,
            sub=sub,
            role=role,
            deny=inbound.forbidden_tools if inbound is not None else frozenset(),
            mem_scope=self._mem_scope(state),
            deadline=deadline,
            budgets=budgets,
            models=frozenset({models[phase]}),
        )
        opening = phase_start_telemetry(
            self._schema,
            phase=phase,
            visit=visit,
            directive=inbound,
            directive_origin=inbound_origin if inbound is not None else None,
            open_findings=[
                FindingView(
                    origin_phase=f.origin_phase,
                    hypothesis=f.directive.hypothesis,
                    required_tools=f.directive.required_tools,
                )
                for f in state.findings
            ],
            prior_attempts=len(state.attempts),
            recalled_memories=priming.span_view(),
        )
        with self._monitor.span(
            phase_span_name(phase), SpanKind.PHASE, attributes=opening.attributes
        ) as span:
            record_phase_start(span, opening)
            carrier: dict[str, str] = {}
            self._monitor.inject(carrier)
            spec = PhaseSpec(
                run_id=run_id,
                phase=phase,
                visit=visit,
                system=system,
                mcp_url=endpoint,
                token=token.token,
                token_expires_at=token.expires_at,
                refresh_url=self._refresh_url,
                model_tier=self._schema.phase_model_tier(phase),
                model=models[phase],
                model_catalog_digest=self._pricing.digest(),
                budgets=budgets,
                deadline=deadline,
                triggers=phase_def.triggers,
                finish_tool=finish_tool_spec(phase_def.triggers),
                directive=inbound,
                span_context=carrier,
            )
            self._bus.publish(
                PhaseStarted(
                    run_id=run_id,
                    origin=Origin.ENGINE,
                    occurred_at=self._clock(),
                    phase=phase,
                    visit=visit,
                )
            )
            events: list[ToolCalled] = []

            def on_event(event: ToolCalled) -> None:
                if (event.run_id, event.phase, event.visit) != (run_id, phase, visit):
                    _log.warning("Dropping a tool event for another visit: %s", event)
                    return
                events.append(event)
                state.tool_events.append(event)
                self._bus.publish(event)

            await self._register_provenance(sub, system, deadline)
            try:
                await self._open_visit(state, tools, visit, sub)
                outcome = await self._dispatch(spec, on_event, deadline, cancel)
            finally:
                # Refresh stops as the worker's run ends, so its last token
                # dies within its lifetime.
                self._tokens.close(sub)
                await self._release_provenance(sub)
            await self._close_visit(state, tools, visit)
            if outcome is None:
                raise _Cancelled
            own_trigger = outcome.trigger or self._schema.budget_exhausted_trigger(phase)
            end_context = PhaseEndContext(
                run_id,
                phase,
                visit,
                outcome,
                own_trigger,
                phase_def.triggers,
                tuple(events),
                tuple(state.history),
                tools,
            )
            override = await run_policy_hook(
                state.ledger, "on_phase_end", lambda: self._policy.on_phase_end(end_context)
            )
            end = _phase_end(end_context, override)
            signal = self._profile.progress_signal
            score = signal.score(events) if signal is not None else None
            await self._check_transition(span, end_context, end, inbound, cancel)
            self._record_phase_end(span, end_context, end, inbound, role)
        record = VisitRecord(
            phase=phase,
            visit=visit,
            outcome=outcome,
            trigger=end.trigger,
            directive=end.directive,
            transition_overridden=end.overridden,
            score=score.value if score is not None else None,
            started_at=opened,
            ended_at=self._clock(),
        )
        self._bus.publish(
            PhaseFinished(
                run_id=run_id,
                origin=Origin.ENGINE,
                occurred_at=record.ended_at,
                phase=phase,
                visit=visit,
                trigger=record.trigger,
                budget_exhausted=outcome.exhausted is not None,
                cost=outcome.cost,
            )
        )
        state.memory_seq = await self._memory.remember_phase(
            PhaseMemoryContext(
                run_id=run_id,
                phase=phase,
                visit=visit,
                goal=state.goal,
                outcome=outcome,
                trigger=end.trigger,
                directive=end.directive,
                success_trigger=self._schema.success_trigger,
                tool_events=tuple(events),
                history=tuple(state.history),
            ),
            state.memory_scope,
            state.memory_seq,
        )
        return _Visit(record, frozenset(e.tool for e in events), score)

    async def _register_provenance(
        self, sub: str, system: Sequence[Section], deadline: datetime | None
    ) -> None:
        """Tell the guard service which of the visit's sections the engine wrote (7.6).

        A failure only means the guard service screens those sections too, so
        it is logged, not raised (``governor_core.engine.provenance``).
        """
        try:
            await self._provenance.register(sub, trusted_texts(system), deadline)
        except Exception:
            _log.warning("Could not register provenance for %s", sub, exc_info=True)

    async def _release_provenance(self, sub: str) -> None:
        try:
            await self._provenance.release(sub)
        except Exception:
            _log.warning("Could not release provenance for %s", sub, exc_info=True)

    def _mem_scope(self, state: _RunState) -> str | None:
        """The ``mem_scope`` claim, ``<domain>:<key>``, from the domain's memory scope (plan 4.2).

        ``None`` (no memory for the run) when preflight returned no scope.
        """
        if state.memory_scope is None:
            return None
        return state.memory_scope.claim(self._domain.name)

    async def _dispatch(
        self,
        spec: PhaseSpec,
        on_event: Callable[[ToolCalled], None],
        deadline: datetime | None,
        cancel: asyncio.Event,
    ) -> PhaseOutcome | None:
        """The visit's outcome; a deadline outcome if it passed; ``None`` if cancelled."""
        work = asyncio.ensure_future(self._dispatcher.dispatch(spec, on_event))
        cancelled = asyncio.ensure_future(cancel.wait())
        waits: set[asyncio.Future[object]] = {work, cancelled}  # type: ignore[arg-type]  # mixed result types
        timer: asyncio.Future[None] | None = None
        if deadline is not None:
            remaining = max((deadline - self._clock()).total_seconds(), 0.0)
            timer = asyncio.ensure_future(self._sleep(remaining))
            waits.add(timer)  # type: ignore[arg-type]  # see above
        try:
            done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in (cancelled, timer):
                if waiter is not None and not waiter.done():
                    waiter.cancel()
        if work in done:
            return work.result()
        # The deadline passed or the run was cancelled: stop the worker's run
        # and wait for it to stop (the dispatcher's contract) before going on.
        work.cancel()
        try:
            await work
        except asyncio.CancelledError:
            pass
        except Exception:
            _log.warning("The cancelled phase run ended with an error", exc_info=True)
        if cancel.is_set():
            return None
        _log.warning("Phase %s visit %d passed its deadline", spec.phase, spec.visit)
        return PhaseOutcome(exhausted=BudgetDimension.DEADLINE)

    async def _open_visit(self, state: _RunState, tools: EngineTools, visit: int, sub: str) -> None:
        """Open the visit fence on every tool server, so the visit's calls are accepted."""
        for target in self._profile.tool_servers:
            result = await tools.call(
                QualifiedTool(target=target, tool=OPEN_VISIT), {"visit": visit, "sub": sub}
            )
            if result.is_error:
                raise RuntimeError(f"{target} could not open visit {visit}: {result.text[:300]}")
        ensure_no_denials(state.ledger, after=OPEN_VISIT)

    async def _close_visit(self, state: _RunState, tools: EngineTools, visit: int) -> None:
        """The visit fence's engine side: every tool server cancels the run's jobs and drains."""
        for target in self._profile.tool_servers:
            result = await tools.call(
                QualifiedTool(target=target, tool=CANCEL_JOBS), {"visit": visit}
            )
            if result.is_error:
                raise RuntimeError(f"{target} could not close visit {visit}: {result.text[:300]}")
        ensure_no_denials(state.ledger, after=CANCEL_JOBS)

    async def _check_transition(
        self,
        span: Span,
        context: PhaseEndContext,
        end: PhaseEnd,
        inbound: BacktrackDirective | None,
        cancel: asyncio.Event,
    ) -> None:
        """Ask the transition check (plan 5.5) and flag the phase span. Never fails the run.

        Advisory: the verdict goes on the span and nowhere else, so nothing
        the check says can change the run's path. A cancel of the run cancels
        the check too (the span records ``cancelled``), so a slow decision
        source never holds up a cancel; the next step then stops the run.
        """
        check = self._transition_check
        if check is None:
            return
        phase_def = self._schema.get_phase(context.phase)
        declared = end.trigger in phase_def.triggers
        outcome = context.outcome
        visit = TransitionVisit(
            phase=context.phase,
            trigger=end.trigger,
            target=resolve_transition(phase_def, end.trigger) if declared else None,
            reasoning=outcome.summary,
            tool_events=context.tool_events,
            inbound=inbound,
            brief=self._profile.phase_briefs.get(context.phase),
            signalled=context.trigger if end.overridden else None,
            override_reason=end.reason,
            exhausted=outcome.exhausted.value if outcome.exhausted is not None else None,
            exited_by=outcome.exited_by,
            declared=declared,
        )
        asking = asyncio.ensure_future(check.check(visit))
        cancelled = asyncio.ensure_future(cancel.wait())
        waits: set[asyncio.Future[object]] = {asking, cancelled}  # type: ignore[arg-type]  # mixed result types
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            cancelled.cancel()
            if not asking.done():
                asking.cancel()
        if not asking.done() or asking.cancelled():
            # The run's cancel won: let the check unwind before the visit ends.
            try:
                await asking
            except asyncio.CancelledError:
                # The check's own cancellation is expected; the engine task's is not.
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
            except Exception:
                pass
            span.set_attributes({PhaseAttr.TRANSITION_CHECK: "cancelled"})
            return
        try:
            verdict = asking.result()
        except Exception as exc:
            _log.warning(
                "The transition check failed for phase %s visit %d",
                context.phase,
                context.visit,
                exc_info=True,
            )
            span.set_attributes(
                {
                    PhaseAttr.TRANSITION_CHECK: "error",
                    PhaseAttr.TRANSITION_CHECK_ERROR: f"{type(exc).__name__}: {exc}"[:300],
                }
            )
            return
        span.set_attributes(_verdict_attributes(verdict))

    def _record_phase_end(
        self,
        span: Span,
        context: PhaseEndContext,
        end: PhaseEnd,
        inbound: BacktrackDirective | None,
        role: str,
    ) -> None:
        """Close the phase span by the span contract. Telemetry never fails a run."""
        try:
            telemetry = phase_end_telemetry(
                self._schema,
                context,
                end,
                inbound=inbound,
                role_tools=self._resolved.role(role).tools,
            )
        except Exception:
            _log.exception("Could not build the phase span's closing telemetry")
            return
        record_phase_end(span, telemetry)

    async def _guard_outputs(self, state: _RunState) -> None:
        """G6 (plan 6.5): screen the run's report and artifacts with the output guard.

        However the run ended: a failed or cancelled run's artifacts are
        screened too. The screen fails closed itself (a failed check withholds
        its item), so this never raises.
        """
        run_id = state.request.run_id
        sub = engine_subject(run_id)
        try:
            state.domain_outcome, report = await self._outputs.outcome(
                run_id, sub, state.domain_outcome
            )
            report = report.merge(await self._outputs.artifacts(run_id, sub))
        except Exception:
            # A defect in the screen, not a guard verdict: withhold the report whole.
            _log.exception("The output guard could not screen run %s", run_id)
            state.domain_outcome = {}
            report = OutputGuardReport(
                withheld=("domain_outcome",), failed=1, artifacts_cleared=False
            )
        state.outputs = report
        if report.withheld or report.redacted:
            _log.info(
                "Run %s: the output guard redacted %d and withheld %d of %d items",
                run_id,
                len(report.redacted),
                len(report.withheld),
                report.screened,
            )

    def _record_run_end(self, span: Span, result: RunResult) -> None:
        """The run span's outcome: the domain's attributes and the generic ones,
        which win on a clash, so a domain cannot relabel the run's termination."""
        attributes: dict[str, JsonValue] = {}
        try:
            attributes |= self._outcome_telemetry.run_span_attributes(result.domain_outcome)
        except Exception:
            _log.exception(
                "Could not map run %s's domain outcome to span attributes", result.run_id
            )
        attributes |= {
            **run_end_attributes(
                termination_reason=result.termination_reason,
                cost=result.cost,
                tool_calls=result.tool_calls,
                phases_visited=result.phases_visited,
                backtracks=result.backtracks,
            ),
            RunAttr.RESUMED: result.start is not StartKind.FRESH,
        }
        if result.outputs is not None:
            attributes |= {
                RunAttr.OUTPUTS_SCREENED: result.outputs.screened,
                RunAttr.OUTPUTS_REDACTED: len(result.outputs.redacted),
                RunAttr.OUTPUTS_WITHHELD: len(result.outputs.withheld),
            }
        span.set_attributes(attributes)

    # ----- checkpoints and records ------------------------------------------------

    async def _commit(
        self,
        state: _RunState,
        tools: EngineTools,
        record: VisitRecord,
        position: int,
        next_phase: str | None,
    ) -> None:
        """Save the ledger checkpoint, then commit it in the run's index."""
        target = self._profile.checkpoint_target
        if target is None or state.fingerprint is None:
            return
        run_id = state.request.run_id
        result = await tools.call(
            QualifiedTool(target=target, tool=SAVE_CHECKPOINT),
            {
                "phase": record.phase,
                "phase_index": position,
                "visit": record.visit,
            },
        )
        ensure_no_denials(state.ledger, after=SAVE_CHECKPOINT)
        latest: CheckpointRef | None = None
        content = result.structured_content or {}
        if result.is_error:
            _log.warning("save_checkpoint failed for %s: %s", record.phase, result.text[:300])
        else:
            try:
                latest = CheckpointRef.model_validate(
                    {"run_id": run_id, "name": content.get("name"), "sha256": content.get("sha256")}
                )
            except ValidationError:
                _log.warning("save_checkpoint returned no name and hash: %s", content)
            else:
                if not is_checkpoint_name(latest.name):
                    _log.warning(
                        "Checkpoint %s is not named by checkpoint_name, so it is never pruned",
                        latest.name,
                    )
        if state.committed and state.committed[-1].record is record:
            state.committed[-1] = state.committed[-1].model_copy(update={"checkpoint": latest})
        index = CheckpointIndex(
            run_id=run_id,
            fingerprint=state.fingerprint,
            goal=state.goal,
            committed=tuple(state.committed),
            attempts=tuple(state.attempts),
            latest=latest,
            next_phase=next_phase,
            updated_at=self._clock(),
        )
        await self._store.write(
            StoredRef(run_id=run_id, tree=StoreTree.RECORDS, name=CHECKPOINT_INDEX_ENTRY),
            index.model_dump_json(indent=2).encode(),
        )
        state.index = index
        await self._prune_checkpoints(state, across_runs=False)

    async def _prune_checkpoints(self, state: _RunState, *, across_runs: bool) -> None:
        """Delete the checkpoints the committed index no longer needs (:func:`plan_prune`).

        Within the run after each commit; across runs once, when the run has
        ended, and only if every other run's index was read. Best effort: a
        failure leaves files on disk, never an index that names a missing
        file, so it is logged and the run goes on.
        """
        index = state.index
        if index is None:
            return
        run_id = index.run_id
        try:
            own = await self._store.list(run_id, StoreTree.CHECKPOINTS)
            plan = plan_prune(
                index,
                [r.name for r in own],
                list(state.others.values()),
                state.finished,
                across_runs=across_runs and state.all_indexes_read,
            )
            for rewritten in plan.rewrites:
                await self._store.write(
                    StoredRef(
                        run_id=rewritten.run_id,
                        tree=StoreTree.RECORDS,
                        name=CHECKPOINT_INDEX_ENTRY,
                    ),
                    rewritten.model_dump_json(indent=2).encode(),
                )
                state.others[rewritten.run_id] = rewritten
        except RunStoreError:
            _log.warning("Could not prune the checkpoints of run %s", run_id, exc_info=True)
            return
        # Every index is rewritten, so each delete is on its own: one that fails
        # (a file a tool server swapped) leaves that file, never the rest.
        for owner, name in plan.deletes:
            try:
                await self._store.delete(
                    StoredRef(run_id=owner, tree=StoreTree.CHECKPOINTS, name=name)
                )
            except RunStoreError:
                _log.warning("Could not delete checkpoint %s/%s", owner, name, exc_info=True)

    async def _remove_targets(self, state: _RunState) -> None:
        await self._remove(state.launched)

    async def _remove(self, launched: list[LaunchedTarget]) -> None:
        for target in reversed(launched):
            try:
                await self._launcher.remove(target)
            except Exception:
                _log.exception("Could not remove tool server %s", target.handle)

    def _result(self, state: _RunState) -> RunResult:
        start = state.start
        return RunResult(
            run_id=state.request.run_id,
            termination_reason=state.termination or FAILED,
            detail=state.detail,
            error=state.error,
            start=start.kind if start is not None else StartKind.FRESH,
            start_note=start.note if start is not None else "",
            source_run=start.source_run if start is not None else None,
            goal=state.goal,
            fingerprint=state.fingerprint,
            phases_visited=tuple(state.phases_visited),
            committed=tuple(b.record for b in state.committed),
            attempts=tuple(state.attempts),
            backtracks=state.backtracks,
            tool_calls=state.tool_calls,
            cost=state.cost,
            domain_outcome=state.domain_outcome,
            outputs=state.outputs,
            denials=state.ledger.denials,
            started_at=state.started_at,
            finished_at=self._clock(),
        )

    async def _write_records(self, result: RunResult) -> None:
        """The run's summary and its denials, in the records only the engine writes."""
        run_id = result.run_id
        for name, data in (
            (SUMMARY_ENTRY, result.model_dump_json(indent=2)),
            (
                DENIALS_ENTRY,
                "[" + ",".join(d.model_dump_json() for d in result.denials) + "]",
            ),
        ):
            await self._store.write(
                StoredRef(run_id=run_id, tree=StoreTree.RECORDS, name=name), data.encode()
            )
