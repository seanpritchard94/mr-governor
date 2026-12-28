"""The engine's composition root builds the advisory transition check from settings (plan 5.5)."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from governor_core.composition import Resolver
from governor_core.decisions import (
    CalibrationGateError,
    CalibrationRecord,
    dump_record,
    record_file_name,
)
from governor_core.engine import DIRECTIVE_USE, JUSTIFIED_USE, TransitionVisit
from governor_core.errors import ConfigurationError
from governor_core.events import Origin, ToolCalled
from governor_core.ports.domain import DomainPack
from governor_core.ports.launcher import ImageRef
from governor_core.ports.monitor import SpanKind
from governor_core.questions import question_digest
from governor_core.registry import Registry
from governor_core.types.directives import BacktrackDirective
from governor_data_science.pack import DataSciencePack
from governor_engine.settings import EngineSettings, TransitionCheckSettings
from governor_engine.wiring import Registries, build_transition_check, wire
from governor_example.catalog import listing_server
from governor_testkit.catalog import approve_kits, write_catalog
from governor_testkit.decisions import ScriptedDecisionClient
from governor_testkit.monitor import InMemoryMonitor

NOTES = ImageRef(repository="mr-governor/example", digest="sha256:" + "0" * 64)

JEV = {"name": "decisions-api", "model": "jev-1.16.0", "client": {"adapter": "scripted-jev"}}
JUDGE = {"name": "llm-judge", "model": "claude-haiku-5-5", "client": {"adapter": "scripted-judge"}}


class World:
    def __init__(self) -> None:
        self.jev = ScriptedDecisionClient()
        self.judge = ScriptedDecisionClient()
        self.built: list[tuple[str, dict[str, Any]]] = []
        self.registries = Registries()
        self.monitor = InMemoryMonitor()
        for name, client in (("scripted-jev", self.jev), ("scripted-judge", self.judge)):
            self.registries.decisions.register(name, self._loader(name, client))

    def _loader(self, name: str, client: ScriptedDecisionClient) -> Any:
        def load(options: dict[str, Any]) -> ScriptedDecisionClient:
            self.built.append((name, dict(options)))
            return client

        return load

    def build(self, settings: dict[str, Any], domain: DomainPack | None = None) -> Any:
        return build_transition_check(
            TransitionCheckSettings.model_validate(settings),
            domain or DataSciencePack(),
            Resolver(),
            self.registries.decisions,
            self.monitor,
        )


def visit(**changes: Any) -> TransitionVisit:
    fields: dict[str, Any] = {
        "phase": "Modeling",
        "trigger": "success",
        "target": "Tuning",
        "reasoning": "Baselines fitted.",
        "tool_events": (
            ToolCalled(
                run_id="run-1",
                origin=Origin.WORKER,
                occurred_at=datetime(2026, 12, 28, tzinfo=UTC),
                phase="Modeling",
                visit=3,
                call_id="c1",
                tool="ds-tools/fit_xgboost",
                arguments_preview='{"target": "Survived"}',
                result_preview="cv AUC 0.86",
            ),
        ),
    }
    fields.update(changes)
    return TransitionVisit(**fields)


def test_each_source_is_built_once_with_its_model_and_the_escalation_is_shared() -> None:
    world = World()
    world.jev.script("transition.justified", 0.9)
    check = world.build({"sources": [JEV, JUDGE], "escalation": JUDGE})

    verdict = asyncio.run(check.check(visit()))

    # Built once each, and the engine named the record's model in the options.
    assert world.built == [
        ("scripted-jev", {"model": "jev-1.16.0"}),
        ("scripted-judge", {"model": "claude-haiku-5-5"}),
    ]
    assert not verdict.flagged
    assert verdict.justified.source == "decisions-api"
    assert verdict.justified.use == JUSTIFIED_USE
    assert world.judge.calls == []
    # The source's call has its own DECISION span under the use's policy span.
    names = [s.name for s in world.monitor.by_kind(SpanKind.DECISION)]
    assert names.count(f"decision.{JUSTIFIED_USE}") == 1
    assert len(names) == 2


def test_a_refusal_escalates_to_the_plain_judge_client() -> None:
    world = World()  # Jev refuses every unscripted question
    world.judge.script("transition.justified", 0.2)
    world.judge.script("transition.directive-applied", 0.95)
    check = world.build({"sources": [JEV], "escalation": JUDGE})

    directive = BacktrackDirective(hypothesis="more features")
    verdict = asyncio.run(check.check(visit(inbound=directive)))

    assert verdict.justified.escalated and verdict.justified.source == "llm-judge"
    assert verdict.justified.flagged  # the judge found it unjustified
    assert verdict.directive_applied is not None
    assert verdict.directive_applied.use == DIRECTIVE_USE
    assert not verdict.directive_applied.flagged
    assert len(world.judge.calls) == 2


def test_a_source_without_a_record_stops_startup() -> None:
    world = World()
    unrecorded = {**JEV, "model": "jev-1.17.0"}
    with pytest.raises(CalibrationGateError, match="jev-1.17.0"):
        world.build({"sources": [unrecorded]})


def test_client_options_cannot_name_another_model() -> None:
    world = World()
    mismatched = {**JEV, "client": {"adapter": "scripted-jev", "options": {"model": "jev-2"}}}
    with pytest.raises(ConfigurationError, match="jev-2"):
        world.build({"sources": [mismatched]})


def test_one_name_cannot_mean_two_configurations() -> None:
    world = World()
    with pytest.raises(ConfigurationError, match="twice, differently"):
        world.build({"sources": [JEV], "escalation": {**JEV, "model": "claude-haiku-5-5"}})
    other_options = {**JUDGE, "client": {"adapter": "scripted-judge", "options": {"x": 1}}}
    with pytest.raises(ConfigurationError, match="twice, differently"):
        world.build({"sources": [JEV, JUDGE], "escalation": other_options})


def _ds_record(model: str) -> CalibrationRecord:
    question = DataSciencePack().questions().resolve("data-science.transition-justified@v1")
    return CalibrationRecord.model_validate(
        {
            "question": question.ref,
            "question_digest": question_digest(question),
            "model": model,
            "status": "provisional",
            "adverse": {"options": ["unsupported", "weak"]},
            "thresholds": {"lower": 0.5, "upper": 0.5},
            "basis": "a test record",
            "fitted_on": date(2026, 12, 28),
        }
    )


def test_a_domain_question_replaces_the_core_one_given_a_record(tmp_path: Path) -> None:
    world = World()
    ds = {"question": "data-science.transition-justified@v1", "adverse": "options:unsupported,weak"}
    with pytest.raises(CalibrationGateError, match="data-science.transition-justified"):
        world.build({"sources": [JEV], "justified": ds, "directive": None})

    record = _ds_record("jev-1.16.0")
    (tmp_path / record_file_name(record.question, record.model)).write_text(dump_record(record))

    world.jev.script(
        "data-science.transition-justified", {"unsupported": 0.1, "weak": 0.1, "justified": 0.8}
    )
    check = world.build(
        {"sources": [JEV], "justified": ds, "directive": None, "calibration_dir": str(tmp_path)}
    )
    verdict = asyncio.run(check.check(visit(inbound=BacktrackDirective(hypothesis="x"))))
    assert verdict.justified.risk == pytest.approx(0.2)
    assert not verdict.flagged
    assert verdict.directive_applied is None  # turned off


def test_the_engine_wires_the_check_from_its_settings_with_the_real_adapters(
    tmp_path: Path,
) -> None:
    """The real entry points: Jev through decisions-api, the judge through llm-judge and llm-anthropic."""
    (tmp_path / "operator.key").write_text("operator-test-key\n")
    settings = EngineSettings.model_validate(
        {
            "domain": {"adapter": "example"},
            "worker_url": "https://worker.invalid",
            "tool_catalog": write_catalog(
                tmp_path / "catalog.json",
                approve_kits({"library": (listing_server(), NOTES)}).catalog,
            ),
            "operator_key_file": str(tmp_path / "operator.key"),
            # G6 (plan 6.5): a domain needs its output guard; never called here.
            "output_guard": {
                "adapter": "guard-service",
                "options": {"url": "https://guard-service.invalid:8443"},
            },
            "transition_check": {
                "sources": [
                    {
                        "name": "decisions-api",
                        "model": "jev-1.16.0",
                        "client": {
                            "adapter": "decisions-api",
                            "options": {"base_url": "https://gateway.invalid:4443"},
                        },
                    }
                ],
                "escalation": {
                    "name": "llm-judge",
                    "model": "claude-haiku-5-5",
                    "client": {
                        "adapter": "llm-judge",
                        "options": {
                            "client": {
                                "adapter": "anthropic",
                                "options": {"base_url": "https://gateway.invalid:4443"},
                            }
                        },
                    },
                },
            },
        }
    )
    resolver = Resolver()
    service = wire(settings, resolver, Registries())
    assert service.manager is not None
    report = resolver._close()
    adapters = {(r.port, r.requested) for r in report.resolutions}
    assert ("decisions", "decisions-api") in adapters
    assert ("decisions", "llm-judge") in adapters


def test_without_settings_the_engine_asks_nothing() -> None:
    assert EngineSettings().transition_check is None
    assert isinstance(Registries().decisions, Registry)
