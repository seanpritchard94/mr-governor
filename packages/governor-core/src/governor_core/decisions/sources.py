"""Building a use's decision sources and calibration catalog from settings (architecture 7.3).

Each service that asks a decision-model question (the engine's transition
check, memory-service's triage, the guards) configures its sources the same
way: a name, the exact model the source asks, and a ``governor.decisions``
adapter with its options. These helpers turn that configuration into
:class:`~governor_core.decisions.use.DecisionSource` values for a
:class:`~governor_core.decisions.use.DecisionUse`. They take the composition
root's :class:`~governor_core.composition.Resolver` and registry, so only a
composition root calls them and the adapters stay unnamed here.

- :func:`build_decision_sources` builds each named source once: a source that
  is both a fallback link and the escalation source (the judge as the chain's
  last link) is one client, and the escalation source is that plain client,
  never a fallback chain of its own (review queue, 5.4 item 20).
- :func:`calibration_catalog` is the core's shipped records, plus any in a
  deployment's directory, which may add records but not redefine one.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from governor_core.composition import Resolver
from governor_core.config import AdapterSelection
from governor_core.decisions.calibration import (
    CalibrationCatalog,
    CalibrationError,
    core_calibration_records,
    load_calibration_records,
)
from governor_core.decisions.use import DecisionSource
from governor_core.decorators import Monitoring, decorate
from governor_core.errors import ConfigurationError
from governor_core.ports.decisions import DECISIONS_PORT, DecisionClient
from governor_core.ports.monitor import Monitor, SpanKind
from governor_core.registry import Registry

__all__ = [
    "DecisionSourceSettings",
    "build_decision_source",
    "build_decision_sources",
    "calibration_catalog",
]


class DecisionSourceSettings(BaseModel):
    """One decision source: its name in the wiring, the exact model it asks, and its adapter.

    ``client`` selects a ``governor.decisions`` adapter (``decisions-api`` or
    ``llm-judge``) with its own options, pointed at the gateway's LLM
    listener; ``model`` is added to the options, so the client asks the model
    the calibration record names. No provider key: the gateway holds it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    model: str = Field(min_length=1)
    client: AdapterSelection


def build_decision_source(
    source: DecisionSourceSettings,
    adapters: Resolver,
    registry: Registry[DecisionClient],
    monitor: Monitor,
) -> DecisionSource:
    """One source: its adapter asks ``source.model``, under a ``DECISION`` span."""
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


def build_decision_sources(
    sources: Sequence[DecisionSourceSettings],
    escalation: DecisionSourceSettings | None,
    adapters: Resolver,
    registry: Registry[DecisionClient],
    monitor: Monitor,
) -> tuple[list[DecisionSource], DecisionSource | None]:
    """The use's fallback links in order, and its escalation source, each name built once.

    A name configured twice must be configured the same way, or start-up
    stops: one name is one client, and a second configuration would
    otherwise be dropped without a word. A name listed twice among
    ``sources`` stops start-up too.
    """
    built: dict[str, DecisionSource] = {}
    configured: dict[str, DecisionSourceSettings] = {}
    for source in [*sources, *([escalation] if escalation is not None else [])]:
        known = configured.get(source.name)
        if known is None:
            configured[source.name] = source
            built[source.name] = build_decision_source(source, adapters, registry, monitor)
        elif known != source:
            raise ConfigurationError(
                f"decision source {source.name!r} is configured twice, differently"
            )
    names = [s.name for s in sources]
    if len(set(names)) != len(names):
        raise ConfigurationError(f"a decision source is listed twice: {names}")
    return [built[n] for n in names], (built[escalation.name] if escalation else None)


def calibration_catalog(directory: str | None) -> CalibrationCatalog:
    """The core's records, merged with the records in ``directory`` if one is given."""
    core = core_calibration_records()
    if directory is None:
        return core
    try:
        return core.merge(load_calibration_records(Path(directory)))
    except (OSError, CalibrationError) as exc:
        raise ConfigurationError(
            f"cannot read the calibration records in {directory!r}: {exc}"
        ) from exc
