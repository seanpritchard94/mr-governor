"""Building a use's sources and calibration catalog from settings (``governor_core.decisions.sources``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from governor_core.composition import Resolver
from governor_core.decisions import (
    DecisionSourceSettings,
    build_decision_sources,
    calibration_catalog,
    core_calibration_records,
    dump_record,
    record_file_name,
)
from governor_core.errors import ConfigurationError
from governor_core.ports.decisions import DECISIONS_PORT, DecisionClient, StubDecisionClient
from governor_core.ports.monitor import NoopMonitor
from governor_core.registry import AdapterOptions, Registry


def _registry(built: list[AdapterOptions]) -> Registry[DecisionClient]:
    reg = Registry(DECISIONS_PORT, entry_points=lambda group: [])

    def load(options: AdapterOptions) -> DecisionClient:
        built.append(options)
        return StubDecisionClient()

    reg.register("stub", load)
    return reg


def _source(name: str, model: str, options: dict[str, str] | None = None) -> DecisionSourceSettings:
    return DecisionSourceSettings.model_validate(
        {"name": name, "model": model, "client": {"adapter": "stub", "options": options or {}}}
    )


def test_each_name_is_built_once_and_asks_its_model() -> None:
    built: list[AdapterOptions] = []
    jev, judge = _source("decisions-api", "jev-1.16.0"), _source("llm-judge", "claude-haiku-5-5")
    sources, escalation = build_decision_sources(
        [jev, judge], judge, Resolver(), _registry(built), NoopMonitor()
    )
    assert [s.name for s in sources] == ["decisions-api", "llm-judge"]
    assert escalation is not None and escalation is sources[1]
    assert [o["model"] for o in built] == ["jev-1.16.0", "claude-haiku-5-5"]


def test_a_name_configured_twice_differently_or_listed_twice_stops_start_up() -> None:
    jev = _source("decisions-api", "jev-1.16.0")
    with pytest.raises(ConfigurationError, match="configured twice"):
        build_decision_sources(
            [jev],
            _source("decisions-api", "claude-haiku-5-5"),
            Resolver(),
            _registry([]),
            NoopMonitor(),
        )
    with pytest.raises(ConfigurationError, match="listed twice"):
        build_decision_sources([jev, jev], None, Resolver(), _registry([]), NoopMonitor())


def test_a_client_naming_another_model_stops_start_up() -> None:
    with pytest.raises(ConfigurationError, match="names model"):
        build_decision_sources(
            [_source("decisions-api", "jev-1.16.0", {"model": "jev-1.15.0"})],
            None,
            Resolver(),
            _registry([]),
            NoopMonitor(),
        )


def test_the_calibration_catalog_adds_a_directory_but_cannot_redefine(tmp_path: Path) -> None:
    core = core_calibration_records()
    assert calibration_catalog(None) is core
    record = core.records[0]
    extra = record.model_copy(update={"model": "jev-test-1"})
    (tmp_path / record_file_name(extra.question, extra.model)).write_text(dump_record(extra))
    merged = calibration_catalog(str(tmp_path))
    assert merged.get(extra.question, "jev-test-1") is not None
    (tmp_path / record_file_name(record.question, record.model)).write_text(dump_record(record))
    with pytest.raises(ConfigurationError, match="calibration records"):
        calibration_catalog(str(tmp_path))
    with pytest.raises(ConfigurationError, match="calibration records"):
        calibration_catalog(str(tmp_path / "missing"))
