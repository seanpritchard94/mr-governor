"""Tests for roc_auc in the report-metric pipeline.

Before this metric landed, ``--metric roc_auc`` runs would silently
fall back to accuracy in fit_* tracking, every calc_metrics call would
report ``Target metric (roc_auc): N/A``, and the early-backtrack
guard would loop FE↔Modeling until loop_guard halted (the 2026-05-17
F1 pit-stop run pattern). compute_report_metrics now accepts y_proba
and calc_metrics extracts it from any estimator with predict_proba.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from governor_ds_tools.schemas import CalcMetricsParams
from governor_ds_tools.tools._helpers import (
    _KNOWN_METRIC_NAMES,
    _resolve_winning_metric,
    compute_report_metrics,
    is_supported_target_metric,
)
from governor_ds_tools.tools.evaluation import calc_metrics
from governor_mcp_kit.ledger import StateLedger


def _trained_lr() -> tuple[LogisticRegression, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    train = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y})
    test = train.iloc[:100].copy()
    model = LogisticRegression().fit(train[["x0", "x1", "x2"]], train["y"])
    return model, train, test


def _ledger_with(
    model: LogisticRegression, dataset: pd.DataFrame, test: pd.DataFrame, metric: str
) -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", dataset)
        await ledger.put("test_data", test)
        await ledger.put("model", model)
        await ledger.put("_config_target_metric", metric)

    asyncio.run(_setup())
    return ledger


class TestComputeReportMetrics:
    def test_roc_auc_binary_requires_y_proba(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        # Without y_proba, roc_auc must be skipped silently.
        out = compute_report_metrics(
            ["roc_auc", "accuracy"],
            y_true,
            y_pred,
            is_classification=True,
        )
        assert "roc_auc" not in out
        assert out["accuracy"] == 1.0

    def test_roc_auc_binary_with_proba_returns_one_on_perfect_split(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        # Two-column proba: P(class=0), P(class=1).
        y_proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
        out = compute_report_metrics(
            ["roc_auc"],
            y_true,
            y_pred,
            is_classification=True,
            y_proba=y_proba,
        )
        assert out["roc_auc"] == pytest.approx(1.0)

    def test_roc_auc_multiclass_with_proba(self) -> None:
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = y_true
        y_proba = np.eye(3)[y_true].astype(float)  # perfect probabilities
        out = compute_report_metrics(
            ["roc_auc"],
            y_true,
            y_pred,
            is_classification=True,
            y_proba=y_proba,
        )
        assert out["roc_auc"] == pytest.approx(1.0)

    def test_roc_auc_via_auc_alias(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_pred = y_true
        y_proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
        out = compute_report_metrics(
            ["auc"],
            y_true,
            y_pred,
            is_classification=True,
            y_proba=y_proba,
        )
        assert out["auc"] == pytest.approx(1.0)


class TestCalcMetricsRocAuc:
    def test_calc_metrics_computes_roc_auc_when_model_supports_predict_proba(self) -> None:
        model, train, test = _trained_lr()
        ledger = _ledger_with(model, train, test, metric="roc_auc")
        result = asyncio.run(
            calc_metrics(
                ledger,
                CalcMetricsParams(model="model", target_col="y"),
            )
        )
        assert "Error:" not in result.message
        # Message no longer contains N/A for the target, must report a value.
        assert "Target metric (roc_auc): N/A" not in result.message
        assert "roc_auc" in result.message
        # And the ledger flag flipped to True.

        async def _flag() -> object:
            return await ledger.get("_target_metric_ever_computed")

        assert asyncio.run(_flag()) is True


class TestSupportedSet:
    def test_roc_auc_in_known_set(self) -> None:
        assert "roc_auc" in _KNOWN_METRIC_NAMES
        assert "auc" in _KNOWN_METRIC_NAMES

    def test_resolve_winning_metric_picks_roc_auc(self) -> None:
        # Now that roc_auc is in the known set, fit_* should rank
        # best_model on it rather than falling back to accuracy.
        assert _resolve_winning_metric("roc_auc", is_classification=True) == "roc_auc"

    def test_is_supported_target_metric(self) -> None:
        assert is_supported_target_metric("roc_auc") is True
        assert is_supported_target_metric("accuracy") is True
        assert is_supported_target_metric("rmse") is True
        # Case-insensitive.
        assert is_supported_target_metric("ROC_AUC") is True
        # Unknown metrics are flagged.
        assert is_supported_target_metric("pr_auc") is False
        assert is_supported_target_metric("log_loss") is False
        # None / empty are treated as "no explicit target", so OK.
        assert is_supported_target_metric(None) is True
        assert is_supported_target_metric("") is True
