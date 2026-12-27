"""The progress signal and the report builder.

Ports the leak checks of GOVERNOR's ``test_leak_defenses.py`` (the encoder
gates there are ds-tools tools and move with them, 1.2) and
``test_summary_metric_reporting.py``, over score reports grouped by phase
instead of a ``WorkflowResult``'s tool logs. Visits pruned by a backtrack are
included because the caller groups every visit's reports, as GOVERNOR's
``attempt_history`` case pins.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from governor_core.engine.progress import Better, ProgressSignal
from governor_core.types.json import JsonObject
from governor_data_science.pack.outcome import (
    DsOutcome,
    build_summary,
    detect_actual_target,
    detect_suspected_leak,
    select_best_for_summary,
)
from governor_data_science.pack.progress import DsProgressSignal
from governor_data_science.pack.results import ScoreReport

if TYPE_CHECKING:
    from tests.conftest import MakeEvent


def report(metric: str, value: float, model: str | None = None) -> ScoreReport:
    return ScoreReport(metrics={metric: value}, model=model)


# ----- progress signal ------------------------------------------------------------------


def test_progress_is_the_best_target_metric_score(make_event: MakeEvent) -> None:
    signal = DsProgressSignal()
    assert isinstance(signal, ProgressSignal)
    events = [
        make_event("fit_xgboost", {"metrics": {"rmse": 3.0, "r2": 0.5}, "target_metric": "rmse"}),
        make_event("fit_lightgbm", {"metrics": {"rmse": 2.5}, "target_metric": "rmse"}, n=2),
        make_event(
            "fit_knn", {"metrics": {"rmse": 0.1}, "target_metric": "rmse"}, is_error=True, n=3
        ),
        make_event(
            "train_final_model",
            {"metrics": {"rmse": 0.0}, "target_metric": "rmse", "model": "final_model"},
            n=4,
        ),
        make_event("get_stats", {"rows": 10}, n=5),
    ]
    assert signal.measure(events) == ("rmse", 2.5)
    progress = signal.score(events)
    assert progress is not None
    assert (progress.value, progress.better) == (2.5, Better.LOWER)
    assert signal.stagnation.triggers == {"below_threshold"}


def test_non_finite_scores_are_skipped(make_event: MakeEvent) -> None:
    events = [
        make_event("fit_a", {"metrics": {"rmse": float("nan")}, "target_metric": "rmse"}),
        make_event("fit_b", {"metrics": {"rmse": 2.0}, "target_metric": "rmse"}, n=2),
        make_event("fit_c", {"metrics": {"rmse": float("-inf")}, "target_metric": "rmse"}, n=3),
    ]
    assert DsProgressSignal().measure(events) == ("rmse", 2.0)


def test_no_target_metric_no_progress(make_event: MakeEvent) -> None:
    assert (
        DsProgressSignal().measure([make_event("fit_xgboost", {"metrics": {"auc": 0.9}})]) is None
    )


# ----- leak detection ---------------------------------------------------------------------


def test_flags_large_positive_gap() -> None:
    leak = detect_suspected_leak(
        {
            "Modeling": [report("balanced_accuracy", 1.0)],
            "Evaluation": [report("balanced_accuracy", 0.80)],
        }
    )
    assert leak is not None
    assert leak["flagged_metrics"] == [
        {"metric": "balanced_accuracy", "training_best": 1.0, "evaluation_best": 0.8, "gap": 0.2}
    ]


def test_no_flag_when_scores_agree() -> None:
    assert (
        detect_suspected_leak(
            {"Tuning": [report("accuracy", 0.85)], "Evaluation": [report("accuracy", 0.84)]}
        )
        is None
    )


def test_small_gap_under_threshold() -> None:
    assert (
        detect_suspected_leak(
            {"Modeling": [report("accuracy", 0.88)], "Evaluation": [report("accuracy", 0.84)]}
        )
        is None
    )


def test_lower_is_better_metric() -> None:
    leak = detect_suspected_leak(
        {"Modeling": [report("rmse", 0.0)], "Evaluation": [report("rmse", 5.0)]}
    )
    assert leak is not None
    assert leak["flagged_metrics"][0]["gap"] == 5.0  # type: ignore[index, call-overload]


def test_no_flag_without_both_phase_groups() -> None:
    assert detect_suspected_leak({"Modeling": [report("accuracy", 1.0)]}) is None
    assert detect_suspected_leak({"Evaluation": [report("accuracy", 0.5)]}) is None


def test_final_model_does_not_mask_a_training_leak() -> None:
    leak = detect_suspected_leak(
        {
            "Tuning": [report("accuracy", 0.93)],
            "Evaluation": [report("accuracy", 0.80), report("accuracy", 1.0, model="final_model")],
        }
    )
    assert leak is not None


# ----- summary ------------------------------------------------------------------------------


def test_reports_configured_and_effective_when_they_match() -> None:
    outcome = DsOutcome(
        configured_target_metric="roc_auc",
        best_config={"target_metric": "roc_auc", "target_score": 0.9},
        target_metric_ever_computed=True,
    )
    summary = build_summary(outcome, {})
    assert summary["configured_target_metric"] == "roc_auc"
    assert summary["effective_scoring_metric"] == "roc_auc"
    assert "target_metric_fallback" not in summary
    assert summary["best"] == {"target_metric": "roc_auc", "target_score": 0.9}


def test_flags_fallback_when_configured_differs_from_effective() -> None:
    outcome = DsOutcome(
        configured_target_metric="roc_auc",
        best_config={"target_metric": "accuracy", "target_score": 0.9},
    )
    fallback = build_summary(outcome, {})["target_metric_fallback"]
    assert isinstance(fallback, dict)
    assert (fallback["configured"], fallback["effective"]) == ("roc_auc", "accuracy")


def test_missing_configured_metric_omits_fields_but_keeps_flag() -> None:
    summary = build_summary(DsOutcome(metrics={"accuracy": 0.8}), {})
    assert "configured_target_metric" not in summary
    assert summary["target_metric_ever_computed"] is False
    assert summary["metrics"] == {"accuracy": 0.8}


def test_historic_peak_wins_only_when_strictly_better() -> None:
    live: JsonObject = {"target_metric": "rmse", "target_score": 2.0}
    better: JsonObject = {"target_metric": "rmse", "target_score": 1.5}
    assert select_best_for_summary(live, better) == (better, live)
    assert select_best_for_summary(live, {"target_metric": "rmse", "target_score": 2.5}) == (
        live,
        None,
    )
    assert select_best_for_summary(live, {"target_metric": "mae", "target_score": 0.1}) == (
        live,
        None,
    )
    assert select_best_for_summary(None, better) == (None, None)


def test_actual_target_comes_from_modeling() -> None:
    reports = {"Modeling": [ScoreReport(metrics={"rmse": 1.0}, target_col="num_sold")]}
    assert detect_actual_target(reports, "sales") == "num_sold"
    assert detect_actual_target({}, "sales") == "sales"


def test_summary_carries_the_leak_flag() -> None:
    reports = {"Modeling": [report("accuracy", 1.0)], "Evaluation": [report("accuracy", 0.7)]}
    assert "suspected_leak" in build_summary(DsOutcome(), reports)


def test_forecasting_metrics_are_lower_is_better() -> None:
    from governor_data_science.pack.metrics import is_lower_better

    for metric in ("rmsle", "mape", "smape", "mase", "wape", "rmse", "logloss"):
        assert is_lower_better(metric), metric
    for metric in ("roc_auc", "balanced_accuracy", "r2", "f1_weighted"):
        assert not is_lower_better(metric), metric


def test_the_outcome_feeds_the_run_span_mapping() -> None:
    from governor_data_science.pack import DataSciencePack
    from governor_data_science.telemetry import RunAttr

    outcome = DsOutcome(
        metrics={"balanced_accuracy": 0.84},
        target_score=0.8,
        configured_target_metric="balanced_accuracy",
        target_metric_ever_computed=True,
        best_model_stale_reason="FE after fit",
    ).model_dump(mode="json")
    attrs = DataSciencePack().outcome_telemetry().run_span_attributes(outcome)
    assert attrs == {
        RunAttr.TARGET_SCORE: 0.8,
        RunAttr.CONFIGURED_TARGET_METRIC: "balanced_accuracy",
        RunAttr.TARGET_METRIC_EVER_COMPUTED: True,
        RunAttr.BEST_MODEL_STALE_REASON: "FE after fit",
        "governor.metric.balanced_accuracy": 0.84,
    }
