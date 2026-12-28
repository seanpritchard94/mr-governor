"""The engine's composition root: the only place that names concrete adapters."""

from __future__ import annotations

import ssl
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import httpx2
from pydantic import BaseModel, ConfigDict, HttpUrl, SecretStr
from starlette.applications import Starlette

from governor_core.composition import Resolver, StartupReport, close_if_closable, compose
from governor_core.engine import ToolSessionFactory, WorkflowEngine
from governor_core.errors import ConfigurationError
from governor_core.events import EventBus
from governor_core.fail_mode import FailMode
from governor_core.model_catalog import ModelCatalog, default_model_catalog, load_model_catalog
from governor_core.ports.call_log import CALL_LOG_PORT, CallLog, InMemoryCallLog
from governor_core.ports.credentials import (
    CREDENTIAL_ISSUER_PORT,
    CredentialIssuer,
    StubCredentialIssuer,
)
from governor_core.ports.domain import DOMAIN_PORT, DomainPack
from governor_core.ports.guard import GUARD_PORT, Guard
from governor_core.ports.launcher import (
    TOOL_SERVER_LAUNCHER_PORT,
    StubToolServerLauncher,
    ToolServerLauncher,
)
from governor_core.ports.monitor import MONITOR_PORT, Monitor
from governor_core.ports.run_store import RUN_STORE_PORT, InMemoryRunStore, RunStore
from governor_core.ports.tools import ToolSession
from governor_core.registry import AdapterOptions, Port, Registry, parse_options
from governor_engine.api import build_app
from governor_engine.dispatcher import HttpPhaseDispatcher
from governor_engine.provenance import HttpProvenanceRegistrar
from governor_engine.records import AuditRecorder
from governor_engine.runs import RunManager
from governor_engine.settings import EngineSettings
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS
from governor_runtime.mcp_session import open_mcp_session

__all__ = ["TOOL_SESSIONS_PORT", "EngineService", "Registries", "McpSessions", "build"]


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

    def __post_init__(self) -> None:
        self.run_store.register("memory", lambda options: InMemoryRunStore())
        self.launcher.register("stub", lambda options: StubToolServerLauncher())
        self.credential_issuer.register("stub", lambda options: StubCredentialIssuer())
        # Empty until the gateway's access-log adapter (2.4): refresh is then
        # bounded by the visit's deadline only (review queue, Phase 2.1).
        self.call_log.register("memory", lambda options: InMemoryCallLog())
        self.tool_sessions.register("mcp", _mcp_sessions)


@dataclass(slots=True)
class EngineService:
    """What the entrypoint serves."""

    settings: EngineSettings
    app: Starlette
    manager: RunManager | None
    report: StartupReport | None = None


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


def wire(
    settings: EngineSettings, adapters: Resolver, registries: Registries | None = None
) -> EngineService:
    registries = registries or Registries()
    monitor = adapters.resolve(registries.monitor, settings.monitor)
    if settings.domain is None:
        return EngineService(settings, build_app(None), None)
    if settings.worker_url is None:
        raise ConfigurationError("GOVERNOR_WORKER_URL is required when a domain is configured")
    domain = adapters.resolve(registries.domain, settings.domain)
    run_store = adapters.resolve(registries.run_store, settings.run_store)
    bus = EventBus()
    recorder = AuditRecorder(run_store)
    recorder.attach(bus)
    issuer = adapters.resolve(registries.credential_issuer, settings.credential_issuer)
    refresh_url = (
        HttpUrl(f"{str(settings.public_url).rstrip('/')}/tokens/refresh")
        if settings.public_url is not None
        else None
    )
    client = httpx2.AsyncClient(
        base_url=str(settings.worker_url).rstrip("/"), verify=_ssl_context(settings)
    )
    guard_client = (
        httpx2.AsyncClient(
            base_url=str(settings.guard_service_url).rstrip("/"),
            verify=_ssl_context(settings),
            timeout=5.0,
        )
        if settings.guard_service_url is not None
        else None
    )
    if settings.output_guard is None:
        # G6 (plan 6.5): every domain declares an output guard, and a guard port has no off mode.
        raise ConfigurationError(
            "GOVERNOR_OUTPUT_GUARD is required when a domain is configured: "
            "the domain's output guard (G6) screens every run's report and artifacts"
        )
    output_guard = adapters.resolve(registries.guard, settings.output_guard)
    engine = WorkflowEngine(
        domain=domain,
        dispatcher=HttpPhaseDispatcher(client),
        launcher=adapters.resolve(registries.launcher, settings.launcher),
        sessions=adapters.resolve(registries.tool_sessions, settings.tool_sessions),
        issuer=issuer,
        call_log=adapters.resolve(registries.call_log, settings.call_log),
        run_store=run_store,
        pricing=_model_catalog(settings),
        monitor=monitor,
        bus=bus,
        images=settings.images,
        default_models=settings.models,
        gateway_mcp_url=settings.gateway_mcp_url,
        refresh_url=refresh_url,
        max_iterations=settings.max_iterations,
        token_ttl=timedelta(seconds=settings.token_ttl_seconds),
        engine_token_ttl=timedelta(seconds=settings.engine_token_ttl_seconds),
        provenance=HttpProvenanceRegistrar(guard_client) if guard_client is not None else None,
        output_guard=output_guard,
    )
    manager = RunManager(engine, bus, recorder, run_store)

    async def shutdown() -> None:
        try:
            await client.aclose()
            if guard_client is not None:
                await guard_client.aclose()
            await close_if_closable(output_guard)
        finally:
            monitor.shutdown()

    app = build_app(manager, on_shutdown=shutdown, issuer=issuer, tokens=engine.tokens)
    return EngineService(settings, app, manager)


def build() -> EngineService:
    """Read the settings from the environment and wire the service."""
    service, report = compose(EngineSettings, wire)
    service.report = report
    return service
