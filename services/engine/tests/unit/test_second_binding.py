"""The second bindings (plan 5.7): jev-1.14.0 (record 0025) and a second vendor (record 0032).

``jev-1.14.0`` binds by configuration alone. Google's ``gemini-decision-2``,
through OpenRouter, binds by configuration plus one more adapter in the
selection, ``decisions-keys``, because it takes no dot in a question key.

``infra/decisions`` holds everything the binding needs: a deployment model
catalog that prices ``jev-1.14.0``, its calibration records (fitted live)
and the calibration gateway's route. These tests build the transition check
through the engine's composition root, as production does, and show that the
model name, the catalog file and the calibration directory are the only
differences between the two bindings, and that each binding's own record
decides how an answer reads.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import yaml

from governor_core.composition import Resolver
from governor_core.decisions import (
    CalibrationGateError,
    core_calibration_records,
    load_calibration_records,
)
from governor_core.engine import TransitionVisit
from governor_core.errors import ConfigurationError
from governor_core.model_catalog import ModelKind, default_model_catalog, load_model_catalog
from governor_core.ports.launcher import ImageRef
from governor_core.questions import core_question_catalog, question_digest
from governor_engine.settings import EngineSettings, TransitionCheckSettings
from governor_engine.wiring import Registries, build_transition_check, wire
from governor_example.catalog import listing_server
from governor_example.pack import ExamplePack
from governor_testkit.catalog import approve_kits, write_catalog
from governor_testkit.decisions import ScriptedDecisionClient
from governor_testkit.monitor import InMemoryMonitor

NOTES = ImageRef(repository="mr-governor/example", digest="sha256:" + "0" * 64)

SECOND = Path(__file__).resolve().parents[4] / "infra" / "decisions"
CATALOG = SECOND / "model-catalog.yaml"
RECORDS = SECOND / "records"
CORE_GATEWAY = SECOND.parents[1] / "packages" / "governor-core" / "calibration" / "gateway.yaml"
QUESTIONS = (
    "transition.justified@v1",
    "transition.directive-applied@v1",
    "memory.durable-specific@v1",
)
GATEWAY = "https://gateway.invalid:4443"
VENDOR = "gemini-decision-2"


def _jev(model: str, **options: Any) -> dict[str, Any]:
    return {
        "name": "decisions-api",
        "model": model,
        "client": {"adapter": "decisions-api", "options": {"base_url": GATEWAY, **options}},
    }


def _judge(**options: Any) -> dict[str, Any]:
    return {
        "name": "llm-judge",
        "model": "claude-haiku-5-5",
        "client": {
            "adapter": "llm-judge",
            "options": {
                "client": {"adapter": "anthropic", "options": {"base_url": GATEWAY}},
                **options,
            },
        },
    }


def _gemini(**options: Any) -> dict[str, Any]:
    source = _jev(VENDOR, **options)
    source["client"] = {"adapter": "decisions-keys", "options": {"client": source["client"]}}
    return source


def _second_vendor() -> dict[str, Any]:
    """The transition check's settings for the second vendor's model."""
    settings = _second_binding()
    settings["sources"][0] = _gemini(model_catalog=str(CATALOG))
    return settings


def _second_binding() -> dict[str, Any]:
    """The transition check's settings for jev-1.14.0: the whole of the switch."""
    catalog = {"model_catalog": str(CATALOG)}
    return {
        "sources": [_jev("jev-1.14.0", **catalog), _judge(**catalog)],
        "escalation": _judge(**catalog),
        "calibration_dir": str(RECORDS),
    }


def _build(settings: dict[str, Any], registries: Registries | None = None) -> Any:
    return build_transition_check(
        TransitionCheckSettings.model_validate(settings),
        ExamplePack(),
        Resolver(),
        (registries or Registries()).decisions,
        InMemoryMonitor(),
    )


def test_the_deployment_catalog_is_the_default_plus_two_decision_models() -> None:
    deployment = load_model_catalog(CATALOG)
    default = default_model_catalog()
    assert deployment.ids() == [*default.ids(), "jev-1.14.0", VENDOR]
    # The copy has not drifted from the core's default.
    for model in default.ids():
        assert deployment.get(model) == default.get(model)
    assert (deployment.as_of, deployment.source) == (default.as_of, default.source)
    entry = deployment.require("jev-1.14.0", ModelKind.DECISIONS)
    assert entry.provider == "typesafe"
    assert default.get("jev-1.14.0") is None  # the core is unchanged
    vendor = deployment.require(VENDOR, ModelKind.DECISIONS)
    assert vendor.provider == "openrouter"
    assert default.get(VENDOR) is None


def test_the_calibration_gateway_is_the_cores_plus_two_routes() -> None:
    core = yaml.safe_load(CORE_GATEWAY.read_text(encoding="utf-8"))
    second = yaml.safe_load((SECOND / "gateway.yaml").read_text(encoding="utf-8"))
    route = {
        "name": "jev-1.14.0",
        "provider": "typesafe",
        "params": {"apiKey": "$TYPESAFE_API_KEY"},
    }
    # OpenRouter's Decisions API takes the SystemOne shape at its own path.
    vendor = {
        "name": VENDOR,
        "provider": {
            "custom": {
                "providerOverride": "openai",
                "formats": [{"type": "systemOne", "path": "/api/v1/decisions"}],
            }
        },
        "params": {
            "model": "google/gemini-decision-2",
            "baseUrl": "https://openrouter.ai",
            "apiKey": "$OPENROUTER_API_KEY",
        },
    }
    models = core["llm"]["models"]
    core["llm"]["models"] = [models[0], route, vendor, *models[1:]]
    assert second == core


def test_the_records_fit_the_core_questions_and_add_to_the_core_records() -> None:
    records = load_calibration_records(RECORDS)
    questions = core_question_catalog()
    for model in ("jev-1.14.0", VENDOR):
        held = sorted(r.question for r in records.records if r.model == model)
        assert held == sorted(QUESTIONS), model
    for record in records.records:
        assert record.model in ("jev-1.14.0", VENDOR)
        assert record.question_digest == question_digest(questions.resolve(record.question))
        # The core ships no record for this model, so the directory only adds.
        assert core_calibration_records().get(record.question, record.model) is None
    core_calibration_records().merge(records)


def _engine(tmp_path: Path, transition_check: dict[str, Any]) -> EngineSettings:
    """The example domain's engine with an approved catalog and the operator's key."""
    (tmp_path / "operator.key").write_text("operator-test-key\n")
    return EngineSettings.model_validate(
        {
            "domain": {"adapter": "example"},
            "worker_url": "https://worker.invalid",
            "model_catalog": str(CATALOG),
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
            "transition_check": transition_check,
        }
    )


def test_the_engine_binds_jev_1_14_from_settings_with_the_real_adapters(tmp_path: Path) -> None:
    settings = _engine(tmp_path, _second_binding())
    resolver = Resolver()
    service = wire(settings, resolver, Registries())
    assert service.manager is not None
    adapters = {(r.port, r.requested) for r in resolver._close().resolutions}
    assert ("decisions", "decisions-api") in adapters


def test_the_engine_binds_the_second_vendor_from_settings_with_the_real_adapters(
    tmp_path: Path,
) -> None:
    resolver = Resolver()
    wire(_engine(tmp_path, _second_vendor()), resolver, Registries())
    adapters = {(r.port, r.requested) for r in resolver._close().resolutions}
    assert ("decisions", "decisions-keys") in adapters


def test_without_its_records_the_second_vendor_does_not_start(tmp_path: Path) -> None:
    settings = _second_vendor()
    del settings["calibration_dir"]
    with pytest.raises(CalibrationGateError, match=VENDOR):
        wire(_engine(tmp_path, settings), Resolver(), Registries())
    settings = _second_vendor()
    settings["sources"][0] = _gemini()  # the core's default catalog does not price it
    with pytest.raises(ConfigurationError, match=VENDOR):
        wire(_engine(tmp_path, settings), Resolver(), Registries())


def test_without_its_records_the_second_binding_does_not_start(tmp_path: Path) -> None:
    settings = _second_binding()
    del settings["calibration_dir"]
    with pytest.raises(CalibrationGateError, match="jev-1.14.0"):
        wire(_engine(tmp_path, settings), Resolver(), Registries())


def test_without_its_catalog_the_second_binding_does_not_start(tmp_path: Path) -> None:
    settings = _second_binding()
    settings["sources"][0] = _jev("jev-1.14.0")  # the core's default catalog
    with pytest.raises(ConfigurationError, match="jev-1.14.0"):
        wire(_engine(tmp_path, settings), Resolver(), Registries())


def _visit() -> TransitionVisit:
    return TransitionVisit(
        phase="Collect",
        trigger="success",
        target="Write",
        reasoning="Noted both facts.",
        tool_events=(),
    )


@pytest.mark.parametrize(
    ("model", "calibration", "flagged"),
    [
        ("jev-1.16.0", {}, True),
        ("jev-1.14.0", {"calibration_dir": str(RECORDS)}, False),
        (VENDOR, {"calibration_dir": str(RECORDS)}, False),
    ],
)
def test_the_same_answer_reads_against_each_bindings_own_record(
    model: str, calibration: dict[str, str], flagged: bool
) -> None:
    # The model says 0.505 that the transition was justified: a risk of 0.495,
    # above 1.16.0's threshold and below 1.14.0's and Gemini Decision 2's.
    # Only the records differ.
    jev = ScriptedDecisionClient()
    jev.script("transition.justified", 0.505)
    registries = Registries()
    registries.decisions.register("scripted-jev", lambda options: jev)
    source = {"name": "decisions-api", "model": model, "client": {"adapter": "scripted-jev"}}
    check = _build({"sources": [source], "directive": None, **calibration}, registries)

    verdict = asyncio.run(check.check(_visit()))

    assert verdict.justified.risk == pytest.approx(0.495)
    assert verdict.justified.flagged is flagged
    assert verdict.justified.calibration == f"transition.justified@v1:{model}"
