"""The scorecard, ported from GOVERNOR's ``test_scorecard.py`` and ``test_past_peak_hard_gate.py``.

GOVERNOR's ``calc_metrics`` guard tests in the same file test a ds-tools tool
and move with it (1.2). The emoji markers of the reflection are dropped, so
the assertions match the words only.
"""

from __future__ import annotations

import pytest

from governor_data_science.pack.scorecard import (
    STAGNATION_HARD_GATE,
    STAGNATION_HARD_GATE_PAST_PEAK,
    STAGNATION_WINDOW,
    Scorecard,
    is_past_peak,
)


def push_flat(sc: Scorecard, score: float, metric: str = "balanced_accuracy") -> None:
    for _ in range(STAGNATION_WINDOW):
        sc.record("fit_catboost", {metric: score}, len(sc.entries) + 1, "Modeling")


class TestStagnationDetection:
    def test_flat_plateau_detected(self) -> None:
        sc = Scorecard()
        push_flat(sc, 0.97)
        assert sc.detect_stagnation() == (True, "balanced_accuracy")

    def test_clear_improvement_not_flagged(self) -> None:
        sc = Scorecard()
        for i in range(STAGNATION_WINDOW):
            sc.record("fit_xgboost", {"auc": 0.70 + i * 0.02}, i + 1, "Modeling")
        assert sc.detect_stagnation() == (False, None)

    def test_no_improvement_vs_best_is_flagged(self) -> None:
        sc = Scorecard()
        sc.record("fit_catboost", {"balanced_accuracy": 0.97}, 1, "Modeling")
        for i in range(STAGNATION_WINDOW):
            sc.record("fit_catboost", {"balanced_accuracy": 0.965}, i + 2, "Modeling")
        assert sc.detect_stagnation() == (True, "balanced_accuracy")


class TestConsecutiveStagnantCounter:
    def test_counter_increments_on_each_stagnant_reflection(self) -> None:
        sc = Scorecard()
        push_flat(sc, 0.96)
        sc.build_reflection()
        assert sc.consecutive_stagnant_count == 1
        push_flat(sc, 0.96)
        sc.build_reflection()
        assert sc.consecutive_stagnant_count == 2

    def test_counter_resets_on_new_best(self) -> None:
        sc = Scorecard()
        push_flat(sc, 0.96)
        sc.build_reflection()
        sc.record("fit_lightgbm", {"balanced_accuracy": 0.99}, 99, "Modeling")
        assert sc.consecutive_stagnant_count == 0

    def test_hard_gate_threshold_reachable(self) -> None:
        sc = Scorecard()
        for _ in range(STAGNATION_HARD_GATE):
            push_flat(sc, 0.96)
            sc.build_reflection()
        assert sc.consecutive_stagnant_count >= STAGNATION_HARD_GATE


def test_tier_phrases_present() -> None:
    sc = Scorecard()
    for tier in (1, 2, 3):
        push_flat(sc, 0.96)
        assert f"tier {tier}" in sc.build_reflection()


class TestOOFGapDetection:
    def test_large_oof_gap_surfaces_warning_in_reflection(self) -> None:
        sc = Scorecard()
        sc.record("stack_models", {"roc_auc": 0.9262, "roc_auc_oof": 0.9674}, 1, "Tuning")
        push_flat(sc, 0.96)
        text = sc.build_reflection()
        assert "OOF/holdout gap diagnostic" in text
        assert "stack_models" in text
        assert "OOF contamination" in text
        assert "Do not drop a base" in text

    def test_no_warning_when_oof_close_to_holdout(self) -> None:
        sc = Scorecard()
        sc.record("stack_models", {"roc_auc": 0.9456, "roc_auc_oof": 0.9470}, 1, "Tuning")
        push_flat(sc, 0.96)
        assert "OOF/holdout gap diagnostic" not in sc.build_reflection()

    def test_no_warning_when_only_holdout_present(self) -> None:
        sc = Scorecard()
        sc.record("fit_lightgbm", {"roc_auc": 0.9450}, 1, "Modeling")
        push_flat(sc, 0.94)
        assert "OOF/holdout gap diagnostic" not in sc.build_reflection()

    def test_only_warns_once_per_stack(self) -> None:
        sc = Scorecard()
        sc.record("stack_models", {"roc_auc": 0.9262, "roc_auc_oof": 0.9674}, 1, "Tuning")
        push_flat(sc, 0.96)
        assert "OOF/holdout gap diagnostic" in sc.build_reflection()
        sc.record("fit_lightgbm", {"roc_auc": 0.945}, 10, "Tuning")
        push_flat(sc, 0.94)
        assert "OOF/holdout gap diagnostic" not in sc.build_reflection()

    def test_new_stack_after_old_one_warns_again(self) -> None:
        sc = Scorecard()
        sc.record("stack_models", {"roc_auc": 0.9262, "roc_auc_oof": 0.9674}, 1, "Tuning")
        push_flat(sc, 0.96)
        sc.build_reflection()
        sc.record("stack_models", {"roc_auc": 0.9300, "roc_auc_oof": 0.9650}, 10, "Tuning")
        push_flat(sc, 0.94)
        text = sc.build_reflection()
        assert "OOF/holdout gap diagnostic" in text
        assert "0.9300" in text
        assert "0.9650" in text


class TestTargetGapRendering:
    def test_target_met_positive_gap(self) -> None:
        sc = Scorecard()
        sc.record("fit_lightgbm", {"balanced_accuracy": 0.9894}, 1, "Modeling")
        push_flat(sc, 0.97)
        r = sc.build_reflection(target_score=0.985, target_metric="balanced_accuracy")
        assert "Target already met" in r
        assert "+0.0044" in r

    def test_target_not_met_negative_gap(self) -> None:
        sc = Scorecard()
        sc.record("fit_catboost", {"balanced_accuracy": 0.9697}, 1, "Modeling")
        push_flat(sc, 0.965)
        r = sc.build_reflection(target_score=0.985, target_metric="balanced_accuracy")
        assert "Target not yet met" in r
        assert "-0.0153" in r

    def test_lower_better_metric_signing(self) -> None:
        sc = Scorecard()
        sc.record("fit_xgboost_ts", {"mae": 0.42}, 1, "Modeling")
        push_flat(sc, 0.50, metric="mae")
        assert "Target already met" in sc.build_reflection(target_score=0.60, target_metric="mae")

    def test_no_gap_block_when_target_missing(self) -> None:
        sc = Scorecard()
        push_flat(sc, 0.97)
        assert "Target gap" not in sc.build_reflection()


@pytest.mark.parametrize(
    ("metric", "visit_best", "historic", "expected"),
    [
        ("roc_auc", 0.946, 0.948, True),
        ("roc_auc", 0.948, 0.948, False),
        ("roc_auc", 0.951, 0.948, False),
        ("rmse", 1.8, 1.5, True),
        ("rmse", 1.4, 1.5, False),
    ],
)
def test_past_peak_numeric_branches(
    metric: str, visit_best: float, historic: float, expected: bool
) -> None:
    assert is_past_peak(metric, visit_best, historic) is expected


@pytest.mark.parametrize(
    ("metric", "visit_best", "historic"),
    [(None, 0.946, 0.948), ("roc_auc", None, 0.948), ("roc_auc", 0.946, None)],
)
def test_past_peak_missing_inputs_default_to_false(
    metric: str | None, visit_best: float | None, historic: float | None
) -> None:
    assert is_past_peak(metric, visit_best, historic) is False


def test_past_peak_threshold_is_strictly_lower() -> None:
    assert STAGNATION_HARD_GATE_PAST_PEAK < STAGNATION_HARD_GATE
