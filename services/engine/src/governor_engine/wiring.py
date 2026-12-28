"""The engine's composition root: the only place that names concrete adapters."""

from __future__ import annotations

import asyncio
import logging
import ssl
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import httpx2
from pydantic import BaseModel, ConfigDict, HttpUrl, SecretStr
from starlette.applications import Starlette

from governor_core.composition import Resolver, StartupReport, close_if_closable, compose
from governor_core.config import AdapterSelection
from governor_core.decisions import (
    AdverseReading,
    CalibrationCatalog,
    CalibrationError,
    DecisionSource,
    DecisionUse,
    core_calibration_records,
    load_calibration_records,
)
from governor_core.decorators import Monitoring, decorate
from governor_core.engine import (
    DIRECTIVE_USE,
    JUSTIFIED_USE,
    DecisionTransitionCheck,
    ToolSessionFactory,
    TransitionCheck,
    WorkflowEngine,
    advisory_policy,
)
from governor_core.engine.outbox import OutboxError
from governor_core.errors import ConfigurationError
from governor_core.events import EventBus
from governor_core.fail_mode import FailMode
from governor_core.model_catalog import ModelCatalog, default_model_catalog, load_model_catalog
from governor_core.ports.call_log import (
    CALL_LOG_PORT,
    CallKind,
    CallLog,
    CallLogWriter,
    CallRecord,
    CallStatus,
    InMemoryCallLog,
)
from governor_core.ports.credentials import (
    CREDENTIAL_ISSUER_PORT,
    CredentialIssuer,
    StubCredentialIssuer,
)
from governor_core.ports.decisions import DECISIONS_PORT, DecisionClient
from governor_core.ports.domain import DOMAIN_PORT, DomainPack
from governor_core.ports.guard import GUARD_PORT, Guard
from governor_core.ports.launcher import (
    TOOL_SERVER_LAUNCHER_PORT,
    StubToolServerLauncher,
    ToolServerLauncher,
)
from governor_core.ports.monitor import (
    MONITOR_PORT,
    AsgiApp,
    Monitor,
    NoopMonitor,
    SpanKind,
    traced_asgi,
)
from governor_core.ports.run_store import RUN_STORE_PORT, InMemoryRunStore, RunStore
from governor_core.ports.tools import ToolSession
from governor_core.questions import QuestionCatalog, core_question_catalog
from governor_core.registry import AdapterOptions, Port, Registry, parse_options
from governor_engine.api import AccessLogReceiver, build_app
from governor_engine.catalog import FilePinnedCatalog
from governor_engine.decision_tokens import DecisionTokenWriter
from governor_engine.dispatcher import HttpPhaseDispatcher
from governor_engine.outbox import SqliteOutbox
from governor_engine.provenance import HttpProvenanceRegistrar
from governor_engine.records import AuditRecorder
from governor_engine.runs import RunManager
from governor_engine.settings import (
    DecisionSourceSettings,
    EngineSettings,
    TransitionCheckSettings,
    TransitionQuestionSettings,
)
from governor_gateway_agentgateway import (
    AGENTGATEWAY_DENIALS,
    AccessLogEntry,
    call_record,
    decode_export,
)
from governor_runtime.mcp_session import open_mcp_session

__all__ = [
    "TOOL_SESSIONS_PORT",
    "EngineService",
    "McpSessions",
    "Registries",
    "access_log_receiver",
    "build",
    "build_transition_check",
]

_log = logging.getLogger(__name__)


TOOL_SESSIONS_PORT = Port[ToolSessionFactory](name="tool_sessions", fail_mode=FailMode.CLOSED)
"""How the engine opens its tool session to the gateway. Fails closed."""


class McpSessions:
    """The engine's tool sessions over MCP streamable HTTP (``governor-runtime``'s adapter).

    Option ``ca_file``: a CA bundle to trust for the gateway (the compose
    stack's development CA); the system store otherwise.
    """

    def __init__(self, ca_file: str | None = None) -> None:
        self._verify: str | bool = ca_file if ca_file is not None else True

    def open(self, endpoint: HttpUrl, token: SecretStr) -> AbstractAsyncContextManager[ToolSession]:
        return open_mcp_session(
            str(endpoint), token, denials=AGENTGATEWAY_DENIALS, verify=self._verify
        )


class _McpOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ca_file: str | None = None


def _mcp_sessions(options: AdapterOptions) -> McpSessions:
    return McpSessions(parse_options(_McpOptions, options).ca_file)


@dataclass(slots=True)
class Registries:
    """The engine's adapter registries, with the in-tree stubs registered."""

    domain: Registry[DomainPack] = field(default_factory=lambda: Registry(DOMAIN_PORT))
    run_store: Registry[RunStore] = field(default_factory=lambda: Registry(RUN_STORE_PORT))
    launcher: Registry[ToolServerLauncher] = field(
        default_factory=lambda: Registry(TOOL_SERVER_LAUNCHER_PORT)
    )
    credential_issuer: Registry[CredentialIssuer] = field(
        default_factory=lambda: Registry(CREDENTIAL_ISSUER_PORT)
    )
    call_log: Registry[CallLog] = field(default_factory=lambda: Registry(CALL_LOG_PORT))
    tool_sessions: Registry[ToolSessionFactory] = field(
        default_factory=lambda: Registry(TOOL_SESSIONS_PORT)
    )
    monitor: Registry[Monitor] = field(default_factory=lambda: Registry(MONITOR_PORT))
    guard: Registry[Guard] = field(default_factory=lambda: Registry(GUARD_PORT))
    decisions: Registry[DecisionClient] = field(default_factory=lambda: Registry(DECISIONS_PORT))

    def __post_init__(self) -> None:
        self.run_store.register("memory", lambda options: InMemoryRunStore())
        self.launcher.register("stub", lambda options: StubToolServerLauncher())
        self.credential_issuer.register("stub", lambda options: StubCredentialIssuer())
        # For a bare engine and tests. The compose stack selects agentgateway's
        # (plan 2.4), found by its entry point: deduplicated and kept in a file.
        self.call_log.register("memory", lambda options: InMemoryCallLog())
        self.tool_sessions.register("mcp", _mcp_sessions)


@dataclass(slots=True)
class EngineService:
    """What the entrypoint serves."""

    settings: EngineSettings
    app: Starlette
    manager: RunManager | None
    report: StartupReport | None = None
    monitor: Monitor = field(default_factory=NoopMonitor)

    def served(self) -> AsgiApp:
        """The app as the entrypoint serves it: with server tracing when the monitor has it."""
        return traced_asgi(self.monitor, self.app)


def _ssl_context(settings: EngineSettings) -> ssl.SSLContext | bool:
    if settings.tls is not None and settings.tls.ca_file is not None:
        return ssl.create_default_context(cafile=settings.tls.ca_file)
    return True


def _model_catalog(settings: EngineSettings) -> ModelCatalog:
    if settings.model_catalog is None:
        return default_model_catalog()
    try:
        return load_model_catalog(Path(settings.model_catalog))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(
            f"cannot read the model catalog {settings.model_catalog!r}: {exc}"
        ) from exc


def _calibration(settings: TransitionCheckSettings) -> CalibrationCatalog:
    core = core_calibration_records()
    if settings.calibration_dir is None:
        return core
    try:
        return core.merge(load_calibration_records(Path(settings.calibration_dir)))
    except (OSError, CalibrationError) as exc:
        raise ConfigurationError(
            f"cannot read the calibration records in {settings.calibration_dir!r}: {exc}"
        ) from exc


def _decision_source(
    source: DecisionSourceSettings,
    adapters: Resolver,
    registry: Registry[DecisionClient],
    monitor: Monitor,
) -> DecisionSource:
    """One source, built once: its adapter asks ``source.model``, under a ``DECISION`` span."""
    options = source.client.options
    if options.get("model", source.model) != source.model:
        raise ConfigurationError(
            f"decision source {source.name!r} names model {source.model!r} "
            f"but its client options name {options['model']!r}"
        )
    selection = AdapterSelection(
        adapter=source.client.adapter, options={**options, "model": source.model}
    )
    client = adapters.resolve(registry, selection)
    # The loader already wraps it in its circuit breaker; the span goes outside.
    monitored = decorate(client, Monitoring(monitor, SpanKind.DECISION), port=DECISIONS_PORT.name)
    return DecisionSource(name=source.name, model=source.model, client=monitored)


def build_transition_check(
    settings: TransitionCheckSettings,
    domain: DomainPack,
    adapters: Resolver,
    registry: Registry[DecisionClient],
    monitor: Monitor,
) -> TransitionCheck:
    """The advisory transition check (plan 5.5): one ``DecisionUse`` per question.

    Each source is built once and shared by both uses. The escalation source
    is a plain client: when it is also one of ``sources`` (the judge as the
    chain's last link), the same client serves both. The calibration gate
    runs here, so a source without a record for its question stops start-up.
    """
    built: dict[str, DecisionSource] = {}
    configured: dict[str, DecisionSourceSettings] = {}
    wanted = [*settings.sources, *([settings.escalation] if settings.escalation else [])]
    for source in wanted:
        known = configured.get(source.name)
        if known is None:
            configured[source.name] = source
            built[source.name] = _decision_source(source, adapters, registry, monitor)
        elif known != source:
            # One name is one client: a second, different configuration would
            # be dropped without a word, so it stops start-up instead.
            raise ConfigurationError(
                f"decision source {source.name!r} is configured twice, differently"
            )
    sources = [built[s.name] for s in settings.sources]
    if len({s.name for s in sources}) != len(sources):
        raise ConfigurationError("the transition check lists a decision source twice")
    escalation = built[settings.escalation.name] if settings.escalation is not None else None
    questions: QuestionCatalog = core_question_catalog().merge(domain.questions())
    calibration = _calibration(settings)

    def use(name: str, question: TransitionQuestionSettings) -> DecisionUse:
        try:
            adverse = AdverseReading.from_label(question.adverse)
        except ValueError as exc:
            raise ConfigurationError(f"{name}: {exc}") from exc
        return DecisionUse(
            advisory_policy(
                name,
                question.question,
                adverse,
                escalate_to=escalation.name if escalation is not None else None,
            ),
            sources=sources,
            fail_mode=FailMode.OPEN,
            questions=questions,
            calibration=calibration,
            escalation=escalation,
            monitor=monitor,
        )

    return DecisionTransitionCheck(
        use(JUSTIFIED_USE, settings.justified),
        use(DIRECTIVE_USE, settings.directive) if settings.directive is not None else None,
    )


def unpriced(entry: AccessLogEntry, record: CallRecord) -> bool:
    """A model call that succeeded with no cost from the gateway (plan 3.3)."""
    return (
        record.kind is CallKind.MODEL and record.status is CallStatus.OK and entry.cost_usd is None
    )


def _tool_catalog(settings: EngineSettings) -> FilePinnedCatalog:
    """The pinned catalog's file. A domain's roles name tools, so it always needs one."""
    if settings.tool_catalog is None:
        raise ConfigurationError(
            "a domain is configured: set GOVERNOR_TOOL_CATALOG to the pinned tool catalog "
            "(mrg catalog approve)"
        )
    return FilePinnedCatalog(Path(settings.tool_catalog))


def access_log_receiver(key_file: str, call_log: CallLog) -> AccessLogReceiver:
    """``POST /v1/logs`` for agentgateway's OTLP export: each tool call into ``call_log``."""
    if not isinstance(call_log, CallLogWriter):
        raise ConfigurationError(
            "the gateway's access log needs a call log that accepts appends; "
            "select the agentgateway call log or unset GOVERNOR_ACCESS_LOG_KEY_FILE"
        )
    key = read_key(key_file, "the access-log key")
    writer = call_log

    def ingest(body: bytes) -> int:
        recorded = 0
        for entry in decode_export(body):
            record = call_record(entry)
            if record is not None:
                if unpriced(entry, record):
                    # Recorded at $0, so say so: the audit's cost is short by this call.
                    _log.warning(
                        "The gateway logged no cost for a %s call by %s: recorded at $0; "
                        "check that the model is in the compiled cost catalog",
                        record.model,
                        record.sub,
                    )
                writer.append(record)
                recorded += 1
        if recorded:
            _log.info("Recorded %d tool calls from the gateway's access log", recorded)
        return recorded

    return AccessLogReceiver(key=key, ingest=ingest)


def read_key(path: str, what: str) -> SecretStr:
    """A non-empty key from a file, at start-up (a missing or empty one stops it)."""
    try:
        key = Path(path).read_text("utf-8").strip()
    except OSError as exc:
        raise ConfigurationError(f"cannot read {what} {path!r}: {exc}") from exc
    if not key:
        raise ConfigurationError(f"{what} {path!r} is empty")
    return SecretStr(key)


def _outbox(settings: EngineSettings) -> SqliteOutbox | None:
    """The memory outbox the settings name (plan 4.3); a file it cannot open stops the engine."""
    if settings.outbox_path is None:
        return None
    try:
        return SqliteOutbox(settings.outbox_path)
    except OutboxError as exc:
        raise ConfigurationError(f"cannot open the memory outbox: {exc}") from exc


def wire(
    settings: EngineSettings, adapters: Resolver, registries: Registries | None = None
) -> EngineService:
    registries = registries or Registries()
    monitor = adapters.resolve(registries.monitor, settings.monitor)
    if settings.domain is None:
        return EngineService(settings, build_app(None), None, monitor=monitor)
    if settings.worker_url is None:
        raise ConfigurationError("GOVERNOR_WORKER_URL is required when a domain is configured")
    domain = adapters.resolve(registries.domain, settings.domain)
    run_store = adapters.resolve(registries.run_store, settings.run_store)
    bus = EventBus()
    call_log = adapters.resolve(registries.call_log, settings.call_log)
    recorder = AuditRecorder(
        run_store, call_log, settle=timedelta(seconds=settings.audit_settle_seconds)
    )
    recorder.attach(bus)
    issuer = adapters.resolve(registries.credential_issuer, settings.credential_issuer)
    access_log = (
        access_log_receiver(settings.access_log_key_file, call_log)
        if settings.access_log_key_file is not None
        else None
    )
    refresh_url = (
        HttpUrl(f"{str(settings.public_url).rstrip('/')}/tokens/refresh")
        if settings.public_url is not None
        else None
    )
    # Settings that stop the engine are checked before any client is opened.
    if settings.output_guard is None:
        # G6 (plan 6.5): every domain declares an output guard, and a guard port has no off mode.
        raise ConfigurationError(
            "GOVERNOR_OUTPUT_GUARD is required when a domain is configured: "
            "the domain's output guard (G6) screens every run's report and artifacts"
        )
    catalog = _tool_catalog(settings)
    if settings.operator_key_file is None:
        # Every run route needs the operator's key (record 0030): an engine
        # without one would refuse every caller, so refuse to start instead.
        raise ConfigurationError(
            "GOVERNOR_OPERATOR_KEY_FILE is required when a domain is configured: "
            "the run API answers only the operator's key"
        )
    operator_key = read_key(settings.operator_key_file, "the operator key")
    transition_check = (
        build_transition_check(
            settings.transition_check, domain, adapters, registries.decisions, monitor
        )
        if settings.transition_check is not None
        else None
    )
    client = httpx2.AsyncClient(
        base_url=str(settings.worker_url).rstrip("/"), verify=_ssl_context(settings)
    )
    outbox = _outbox(settings)
    guard_client = (
        httpx2.AsyncClient(
            base_url=str(settings.guard_service_url).rstrip("/"),
            verify=_ssl_context(settings),
            timeout=5.0,
        )
        if settings.guard_service_url is not None
        else None
    )
    output_guard = adapters.resolve(registries.guard, settings.output_guard)
    engine = WorkflowEngine(
        domain=domain,
        dispatcher=HttpPhaseDispatcher(client),
        launcher=adapters.resolve(registries.launcher, settings.launcher),
        sessions=adapters.resolve(registries.tool_sessions, settings.tool_sessions),
        issuer=issuer,
        call_log=call_log,
        run_store=run_store,
        pricing=_model_catalog(settings),
        monitor=monitor,
        bus=bus,
        catalog=catalog,
        default_models=settings.models,
        gateway_mcp_url=settings.gateway_mcp_url,
        refresh_url=refresh_url,
        max_iterations=settings.max_iterations,
        token_ttl=timedelta(seconds=settings.token_ttl_seconds),
        engine_token_ttl=timedelta(seconds=settings.engine_token_ttl_seconds),
        outbox=outbox,
        transition_check=transition_check,
        provenance=HttpProvenanceRegistrar(guard_client) if guard_client is not None else None,
        output_guard=output_guard,
    )
    # Read and checked once now, so a bad catalog, or one for another
    # domain, stops the engine at start rather than failing every run.
    engine.check_catalog(catalog.read())
    manager = RunManager(engine, bus, recorder, run_store, importer=engine.history_importer)
    publisher = engine.memory_publisher
    background: list[asyncio.Task[None]] = []
    writer = (
        DecisionTokenWriter(issuer, settings.decision_tokens)
        if settings.decision_tokens is not None
        else None
    )
    stops: list[Callable[[], Awaitable[None]]] = []

    async def startup() -> None:
        if writer is not None:
            stops.append(writer.start())
        if publisher is not None:
            # Delivers what an earlier engine left in the outbox, then new facts.
            background.append(asyncio.create_task(publisher.run(), name="memory-outbox"))

    async def shutdown() -> None:
        for stop in stops:
            await stop()
        try:
            for task in background:
                task.cancel()
            await asyncio.gather(*background, return_exceptions=True)
            await client.aclose()
            if guard_client is not None:
                await guard_client.aclose()
            await close_if_closable(output_guard)
        finally:
            monitor.shutdown()

    app = build_app(
        manager,
        on_shutdown=shutdown,
        on_startup=startup,
        issuer=issuer,
        tokens=engine.tokens,
        access_log=access_log,
        shared_tools=engine.list_shared_tools,
        operator_key=operator_key,
    )
    return EngineService(settings, app, manager, monitor=monitor)


def build() -> EngineService:
    """Read the settings from the environment and wire the service."""
    service, report = compose(EngineSettings, wire)
    service.report = report
    return service
