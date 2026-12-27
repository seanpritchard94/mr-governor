"""The engine's composition root: the only place that names concrete adapters."""

from __future__ import annotations

import ssl
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import timedelta

import httpx2
from pydantic import HttpUrl, SecretStr
from starlette.applications import Starlette

from governor_core.composition import Resolver, StartupReport, compose
from governor_core.engine import PriceTable, ToolSessionFactory, WorkflowEngine
from governor_core.errors import ConfigurationError
from governor_core.events import EventBus
from governor_core.fail_mode import FailMode
from governor_core.ports.credentials import (
    CREDENTIAL_ISSUER_PORT,
    CredentialIssuer,
    StubCredentialIssuer,
)
from governor_core.ports.domain import DOMAIN_PORT, DomainPack
from governor_core.ports.launcher import (
    TOOL_SERVER_LAUNCHER_PORT,
    StubToolServerLauncher,
    ToolServerLauncher,
)
from governor_core.ports.monitor import MONITOR_PORT, Monitor
from governor_core.ports.run_store import RUN_STORE_PORT, InMemoryRunStore, RunStore
from governor_core.ports.tools import ToolSession, ToolSessionError
from governor_core.registry import Port, Registry
from governor_engine.api import build_app
from governor_engine.dispatcher import HttpPhaseDispatcher
from governor_engine.records import AuditRecorder
from governor_engine.runs import RunManager
from governor_engine.settings import EngineSettings

__all__ = ["TOOL_SESSIONS_PORT", "EngineService", "Registries", "UnavailableSessions", "build"]

TOOL_SESSIONS_PORT = Port[ToolSessionFactory](name="tool_sessions", fail_mode=FailMode.CLOSED)
"""How the engine opens its tool session to the gateway. Fails closed."""


class UnavailableSessions:
    """The default until the streamable-HTTP ``ToolSession`` adapter (plan 1.5) is installed."""

    def open(self, endpoint: HttpUrl, token: SecretStr) -> AbstractAsyncContextManager[ToolSession]:
        return _NoSession()


class _NoSession:
    async def __aenter__(self) -> ToolSession:
        raise ToolSessionError(
            "no ToolSession adapter is configured: set GOVERNOR_TOOL_SESSIONS to an "
            "installed one (the streamable-HTTP adapter arrives in plan 1.5)"
        )

    async def __aexit__(self, *exc_info: object) -> None:
        return None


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
    tool_sessions: Registry[ToolSessionFactory] = field(
        default_factory=lambda: Registry(TOOL_SESSIONS_PORT)
    )
    monitor: Registry[Monitor] = field(default_factory=lambda: Registry(MONITOR_PORT))

    def __post_init__(self) -> None:
        self.run_store.register("memory", lambda options: InMemoryRunStore())
        self.launcher.register("stub", lambda options: StubToolServerLauncher())
        self.credential_issuer.register("stub", lambda options: StubCredentialIssuer())
        self.tool_sessions.register("unavailable", lambda options: UnavailableSessions())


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
    client = httpx2.AsyncClient(
        base_url=str(settings.worker_url).rstrip("/"), verify=_ssl_context(settings)
    )
    engine = WorkflowEngine(
        domain=domain,
        dispatcher=HttpPhaseDispatcher(client),
        launcher=adapters.resolve(registries.launcher, settings.launcher),
        sessions=adapters.resolve(registries.tool_sessions, settings.tool_sessions),
        issuer=adapters.resolve(registries.credential_issuer, settings.credential_issuer),
        run_store=run_store,
        pricing=PriceTable(settings.prices),
        monitor=monitor,
        bus=bus,
        images=settings.images,
        default_models=settings.models,
        gateway_mcp_url=settings.gateway_mcp_url,
        max_iterations=settings.max_iterations,
        token_ttl=timedelta(seconds=settings.token_ttl_seconds),
    )
    manager = RunManager(engine, bus, recorder, run_store)
    return EngineService(settings, build_app(manager, on_shutdown=client.aclose), manager)


def build() -> EngineService:
    """Read the settings from the environment and wire the service."""
    service, report = compose(EngineSettings, wire)
    service.report = report
    return service
