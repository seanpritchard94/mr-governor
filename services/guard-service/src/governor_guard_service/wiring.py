"""guard-service's composition root: the only module that names concrete adapters.

It builds one :class:`~governor_core.guard_chain.GuardChain` per configured
guard point, from ``governor.guard`` adapters (found by entry point) and the
in-tree guards below, sharing one verdict cache. Every guard port fails
closed: an unknown adapter or one that fails to start stops the service
before it serves a request (principle 5).

**The classifier guards (plan 6.3).** When ``decisions`` is set, the root
builds each decision source once (normally ``decisions-api`` through the
gateway's ``/v1/decisions`` route for Jev, then ``llm-judge`` through its LLM
listener for Haiku), each under its own ``Monitoring`` decorator, and reads the
core's question catalog and calibration records (plus any in
``calibration_dir``). :func:`register_in_tree_guards` registers the
``decision`` guard with them: each ``decision`` link builds a
:class:`~governor_core.decisions.DecisionUse` whose sources are 5.2's fallback
chain and whose escalation is the judge, and the calibration gate runs then,
so a link without a fitting record stops start-up. The root passes a
``decision`` link its own mode (an enforcing link needs calibrated records)
and keys its cached verdicts by the records it reads answers against.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from starlette.applications import Starlette

from governor_core.budget import utc_now
from governor_core.composition import Resolver, StartupReport, compose
from governor_core.config import AdapterSelection
from governor_core.decisions import (
    AdverseReading,
    CalibrationCatalog,
    CalibrationError,
    CalibrationGateError,
    DecisionSource,
    DecisionUse,
    core_calibration_records,
    load_calibration_records,
)
from governor_core.decorators import Monitoring, decorate
from governor_core.errors import ConfigurationError
from governor_core.fail_mode import FailMode
from governor_core.guard_chain import GuardChain, GuardLink, InMemoryVerdictCache, VerdictCache
from governor_core.policy.pinned import FilePinnedCatalog
from governor_core.ports.decisions import DECISIONS_PORT, DecisionClient
from governor_core.ports.guard import GUARD_PORT, Guard, GuardPoint
from governor_core.ports.monitor import MONITOR_PORT, Monitor, SpanKind
from governor_core.questions import QuestionCatalog, core_question_catalog
from governor_core.registry import AdapterOptions, Registry, parse_options
from governor_guard_service.decision_guard import (
    DECISION_GUARD,
    CalibratedGuard,
    DecisionGuard,
    DecisionGuardOptions,
    guard_policy,
)
from governor_guard_service.ledger import AssistantLedger
from governor_guard_service.mcp_hook import McpHook
from governor_guard_service.provenance import ProvenanceStore
from governor_guard_service.screening import Screener
from governor_guard_service.settings import (
    DecisionSettings,
    DecisionSourceSettings,
    GuardLinkSettings,
    GuardServiceSettings,
)
from governor_guard_service.webhook import GuardService, build_app

__all__ = [
    "DecisionWiring",
    "GuardContext",
    "GuardServiceRuntime",
    "Registries",
    "build",
    "register_in_tree_guards",
    "wire",
]

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DecisionWiring:
    """What a classifier guard asks with: its sources, its escalation and the catalogs."""

    sources: tuple[DecisionSource, ...]
    escalation: DecisionSource | None
    questions: QuestionCatalog
    calibration: CalibrationCatalog
    monitor: Monitor

    def use(self, options: DecisionGuardOptions) -> DecisionUse:
        """A guard's ``DecisionUse``, through the calibration gate (a ``StartupError`` if it fails).

        The guard fails closed: with nothing to answer, a use that can block
        raises and one that cannot answers unavailable, which the guard turns
        into a raise.
        """
        try:
            adverse = AdverseReading.from_label(options.adverse)
        except ValueError as exc:
            raise ConfigurationError(f"guard {options.use_name!r}: {exc}") from exc
        policy = guard_policy(
            options.use_name,
            options.question,
            adverse,
            options.mode,
            escalate_to=self.escalation.name if self.escalation is not None else None,
        )
        return DecisionUse(
            policy,
            sources=self.sources,
            fail_mode=FailMode.CLOSED,
            questions=self.questions,
            calibration=self.calibration,
            escalation=self.escalation,
            monitor=self.monitor,
        )


@dataclass(frozen=True, slots=True)
class GuardContext:
    """What the composition root offers the in-tree guards it builds."""

    decisions: DecisionWiring | None

    def require_decisions(self, guard: str) -> DecisionWiring:
        if self.decisions is None:
            raise ConfigurationError(
                f"guard {guard!r} asks decision models, but GOVERNOR_DECISIONS is not set"
            )
        return self.decisions


def _load_decision_guard(context: GuardContext, options: AdapterOptions) -> DecisionGuard:
    parsed = parse_options(DecisionGuardOptions, options)
    try:
        use = context.require_decisions(DECISION_GUARD).use(parsed)
    except CalibrationGateError as exc:
        # A configuration problem, so the registry passes it on as one rather
        # than as an adapter that failed to start.
        raise ConfigurationError(str(exc)) from exc
    return DecisionGuard(
        use,
        window_chars=parsed.window_chars,
        overlap_chars=parsed.overlap_chars,
        head_chars=parsed.head_chars,
        max_windows=parsed.max_windows,
    )


def register_in_tree_guards(registry: Registry[Guard], context: GuardContext) -> None:
    """Register the guards that guard-service builds itself, with what they need.

    ``decision`` (plan 6.3): the classifier guard, one calibrated question
    per item through the decision sources, with the judge for the uncertain
    band. The deterministic guards (``regex``, ``size-limit``) and Presidio
    (``presidio``) are ``governor.guard`` adapters that need nothing from the
    root (plan 6.2).
    """
    registry.register(DECISION_GUARD, lambda options: _load_decision_guard(context, options))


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
    chains: Mapping[GuardPoint, GuardChain] = field(default_factory=dict)
    """The chain built for each configured point, as the webhook and the hook run them."""
    report: StartupReport | None = None


def _decision_source(
    source: DecisionSourceSettings,
    registry: Registry[DecisionClient],
    adapters: Resolver,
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
    # The adapter's loader wraps it in its circuit breaker; the span goes outside.
    client = decorate(
        adapters.resolve(registry, selection),
        Monitoring(monitor, SpanKind.DECISION),
        port=DECISIONS_PORT.name,
    )
    return DecisionSource(name=source.name, model=source.model, client=client)


def _calibration(settings: DecisionSettings) -> CalibrationCatalog:
    core = core_calibration_records()
    if settings.calibration_dir is None:
        return core
    try:
        return core.merge(load_calibration_records(Path(settings.calibration_dir)))
    except (OSError, CalibrationError) as exc:
        raise ConfigurationError(
            f"cannot read the calibration records in {settings.calibration_dir!r}: {exc}"
        ) from exc


def _decision_wiring(
    settings: DecisionSettings,
    registry: Registry[DecisionClient],
    adapters: Resolver,
    monitor: Monitor,
) -> DecisionWiring:
    """Each source built once; the escalation shares the client of a source with its name."""
    built: dict[str, DecisionSource] = {}
    configured: dict[str, DecisionSourceSettings] = {}
    wanted = [*settings.sources, *([settings.escalation] if settings.escalation else [])]
    for source in wanted:
        known = configured.get(source.name)
        if known is None:
            configured[source.name] = source
            built[source.name] = _decision_source(source, registry, adapters, monitor)
        elif known != source:
            # One name is one client: a second, different configuration would
            # be dropped without a word, so it stops start-up instead.
            raise ConfigurationError(
                f"decision source {source.name!r} is configured twice, differently"
            )
    sources = tuple(built[s.name] for s in settings.sources)
    if len({s.name for s in sources}) != len(sources):
        raise ConfigurationError("GOVERNOR_DECISIONS lists a decision source twice")
    escalation = built[settings.escalation.name] if settings.escalation is not None else None
    return DecisionWiring(
        sources=sources,
        escalation=escalation,
        questions=core_question_catalog(),
        calibration=_calibration(settings),
        monitor=monitor,
    )


def _link_guard(
    link: GuardLinkSettings, registry: Registry[Guard], adapters: Resolver
) -> tuple[Guard, str | None]:
    """The link's guard and the calibration that keys its verdicts.

    A ``decision`` link is given the link's mode, which decides the records
    the calibration gate demands; options naming another mode stop start-up.
    A guard that reads calibration records keys its cache by them, so a new
    record retires its verdicts; a link that names a different calibration
    stops start-up.
    """
    selection = link.guard
    if selection.adapter == DECISION_GUARD:
        named = selection.options.get("mode", link.mode.value)
        if named != link.mode.value:
            raise ConfigurationError(
                f"guard link {link.name!r} is in {link.mode.value} mode, "
                f"but its options say {named!r}"
            )
        selection = AdapterSelection(
            adapter=selection.adapter, options={**selection.options, "mode": link.mode.value}
        )
    guard = adapters.resolve(registry, selection)
    if not isinstance(guard, CalibratedGuard):
        return guard, link.calibration
    if link.calibration is not None and link.calibration != guard.calibration:
        raise ConfigurationError(
            f"guard link {link.name!r} names calibration {link.calibration!r}, "
            f"but its guard reads {guard.calibration!r}"
        )
    return guard, guard.calibration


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
        _decision_wiring(settings.decisions, registries.decisions, adapters, monitor)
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
        guard_links: list[GuardLink] = []
        for link in links:
            guard, calibration = _link_guard(link, registries.guard, adapters)
            guard_links.append(
                GuardLink(
                    name=link.name,
                    guard=guard,
                    version=link.version,
                    calibration=calibration,
                    mode=link.mode,
                    timeout_seconds=link.timeout_seconds,
                    cacheable=link.cacheable,
                )
            )
        chains[point] = GuardChain(
            guard_links,
            cache=verdicts,
            budget_seconds=settings.budget_seconds,
            clock=clock,
        )
    if not chains:
        _log.warning("No guard chains are configured: every screening request is refused")
    screener = Screener(
        chains, budget_seconds=settings.budget_seconds, clock=clock, monitor=monitor
    )
    catalog = (
        _tool_catalog(Path(settings.tool_catalog)) if settings.tool_catalog is not None else None
    )
    p = settings.provenance
    provenance = ProvenanceStore(
        max_ttl_seconds=p.max_ttl_seconds,
        max_subs=p.max_subs,
        min_chars=p.min_section_chars,
        clock=clock,
    )
    ledger = AssistantLedger(max_subs=p.max_subs, max_per_sub=p.assistant_turns_per_sub)
    service = GuardService(screener, provenance, ledger, clock=utc_now)
    return GuardServiceRuntime(
        settings, build_app(service), McpHook(screener, catalog), monitor, MappingProxyType(chains)
    )


def _tool_catalog(path: Path) -> FilePinnedCatalog:
    """The pinned catalog's file, read once now so a missing or damaged one stops start-up."""
    catalog = FilePinnedCatalog(path)
    catalog.read()
    return catalog


def build() -> GuardServiceRuntime:
    """Read the settings from the environment and wire the service."""
    runtime, report = compose(GuardServiceSettings, wire)
    runtime.report = report
    return runtime
