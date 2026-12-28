"""guard-service's composition root: the only module that names concrete adapters.

It builds one :class:`~governor_core.guard_chain.GuardChain` per configured
guard point, from ``governor.guard`` adapters (found by entry point) and the
in-tree guards below, sharing one verdict cache. Every guard port fails
closed: an unknown adapter or one that fails to start stops the service
before it serves a request (principle 5).

**The decision client (the seam for plan 6.3).** When ``decisions`` is set,
the root builds the decision fallback chain of plan 5.2 (the ``primary``
adapter, normally ``decisions-api`` through the gateway's ``/v1/decisions``
route, then the optional ``judge``, normally ``llm-judge``), each link under
its own ``Monitoring`` decorator, failing closed. :func:`register_in_tree_guards`
hands it to the guards that need one; 6.3 registers its classifier and judge
guards there, so they take the client through their constructor rather than
building their own.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from starlette.applications import Starlette

from governor_core.budget import utc_now
from governor_core.composition import Resolver, StartupReport, compose
from governor_core.decorators import DecisionFallback, FallbackLink, Monitoring, decorate
from governor_core.errors import ConfigurationError
from governor_core.fail_mode import FailMode
from governor_core.guard_chain import GuardChain, GuardLink, InMemoryVerdictCache, VerdictCache
from governor_core.ports.decisions import DECISIONS_PORT, DecisionClient
from governor_core.ports.guard import GUARD_PORT, Guard, GuardPoint
from governor_core.ports.monitor import MONITOR_PORT, Monitor, SpanKind
from governor_core.registry import Registry
from governor_guard_service.ledger import AssistantLedger
from governor_guard_service.mcp_hook import McpHook
from governor_guard_service.provenance import ProvenanceStore
from governor_guard_service.screening import Screener
from governor_guard_service.settings import DecisionSettings, GuardServiceSettings
from governor_guard_service.webhook import GuardService, build_app

__all__ = [
    "GuardContext",
    "GuardServiceRuntime",
    "Registries",
    "build",
    "register_in_tree_guards",
    "wire",
]

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GuardContext:
    """What the composition root offers the in-tree guards it builds."""

    decisions: DecisionClient | None

    def require_decisions(self, guard: str) -> DecisionClient:
        if self.decisions is None:
            raise ConfigurationError(
                f"guard {guard!r} asks decision models, but GOVERNOR_DECISIONS is not set"
            )
        return self.decisions


def register_in_tree_guards(registry: Registry[Guard], context: GuardContext) -> None:
    """Register the guards that guard-service builds itself, with what they need.

    None yet. The deterministic guards (``regex``, ``size-limit``) and
    Presidio (``presidio``) are ``governor.guard`` adapters that need nothing
    from the root (plan 6.2); 6.3 registers its decision-model and judge
    guards here, with ``context.require_decisions(name)`` as their client.
    """


@dataclass(slots=True)
class Registries:
    guard: Registry[Guard] = field(default_factory=lambda: Registry(GUARD_PORT))
    decisions: Registry[DecisionClient] = field(default_factory=lambda: Registry(DECISIONS_PORT))
    monitor: Registry[Monitor] = field(default_factory=lambda: Registry(MONITOR_PORT))


@dataclass(slots=True)
class GuardServiceRuntime:
    """What the entrypoint serves."""

    settings: GuardServiceSettings
    app: Starlette
    hook: McpHook
    monitor: Monitor
    report: StartupReport | None = None


def _decision_client(
    settings: DecisionSettings,
    registry: Registry[DecisionClient],
    adapters: Resolver,
    monitor: Monitor,
) -> DecisionClient:
    selections = [settings.primary, *([settings.judge] if settings.judge is not None else [])]
    links = [
        FallbackLink(
            selection.adapter,
            decorate(
                adapters.resolve(registry, selection),
                Monitoring(monitor, SpanKind.DECISION),
                port=DECISIONS_PORT.name,
            ),
        )
        for selection in selections
    ]
    return DecisionFallback(links, fail_mode=FailMode.CLOSED)


def wire(
    settings: GuardServiceSettings,
    adapters: Resolver,
    registries: Registries | None = None,
    *,
    cache: VerdictCache | None = None,
    clock: Callable[[], float] = time.monotonic,
    in_tree: Callable[[Registry[Guard], GuardContext], None] = register_in_tree_guards,
) -> GuardServiceRuntime:
    registries = registries or Registries()
    monitor = adapters.resolve(registries.monitor, settings.monitor)
    decisions = (
        _decision_client(settings.decisions, registries.decisions, adapters, monitor)
        if settings.decisions is not None
        else None
    )
    in_tree(registries.guard, GuardContext(decisions))
    verdicts = InMemoryVerdictCache(settings.cache_entries) if cache is None else cache
    chains: dict[GuardPoint, GuardChain] = {}
    for point, links in settings.chains.items():
        if not links:
            raise ConfigurationError(
                f"the chain for {point.value} is empty: leave the point out instead"
            )
        chains[point] = GuardChain(
            [
                GuardLink(
                    name=link.name,
                    guard=adapters.resolve(registries.guard, link.guard),
                    version=link.version,
                    calibration=link.calibration,
                    mode=link.mode,
                    timeout_seconds=link.timeout_seconds,
                    cacheable=link.cacheable,
                )
                for link in links
            ],
            cache=verdicts,
            budget_seconds=settings.budget_seconds,
            clock=clock,
        )
    if not chains:
        _log.warning("No guard chains are configured: every screening request is refused")
    screener = Screener(chains, budget_seconds=settings.budget_seconds, clock=clock)
    p = settings.provenance
    provenance = ProvenanceStore(
        max_ttl_seconds=p.max_ttl_seconds,
        max_subs=p.max_subs,
        min_chars=p.min_section_chars,
        clock=clock,
    )
    ledger = AssistantLedger(max_subs=p.max_subs, max_per_sub=p.assistant_turns_per_sub)
    service = GuardService(screener, provenance, ledger, clock=utc_now)
    return GuardServiceRuntime(settings, build_app(service), McpHook(screener), monitor)


def build() -> GuardServiceRuntime:
    """Read the settings from the environment and wire the service."""
    runtime, report = compose(GuardServiceSettings, wire)
    runtime.report = report
    return runtime
