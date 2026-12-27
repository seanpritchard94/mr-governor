"""Tests for the eval_report tool.

Filed as a request_new_tool by the 2026-05-18-13-15-12 run:
calc_metrics returns scalars only, feature_importance covers feature
drivers, and neither gives the full health-check artifact (confusion
matrix, ROC/PR curves, calibration) needed before signaling
Evaluation success.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LinearRegression

from governor_ds_tools.schemas import EvalReportParams
from governor_ds_tools.tools.evaluation import eval_report
from governor_mcp_kit.ledger import StateLedger


def _binary_setup() -> StateLedger:
    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    train = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y})
    test = train.iloc[:100].copy()
    model = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
        train[["x0", "x1", "x2"]],
        train["y"],
    )
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", train)
        await ledger.put("test_data", test)
        await ledger.put("model", model)
        await ledger.put("_config_target_metric", "roc_auc")

    asyncio.run(_setup())
    return ledger


def _multiclass_setup() -> StateLedger:
    rng = np.random.default_rng(0)
    n = 450
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] * 1.0 + rng.normal(scale=0.5, size=n)).round().astype(int)
    y = np.clip(y, -1, 1) + 1  # 3 classes: 0, 1, 2
    train = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y})
    test = train.iloc[:100].copy()
    model = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
        train[["x0", "x1", "x2"]],
        train["y"],
    )
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", train)
        await ledger.put("test_data", test)
        await ledger.put("model", model)

    asyncio.run(_setup())
    return ledger


def _regression_setup() -> StateLedger:
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=(n, 3))
    y = x @ np.array([1.5, -0.7, 0.3]) + rng.normal(scale=0.5, size=n)
    train = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y})
    test = train.iloc[:100].copy()
    model = LinearRegression().fit(train[["x0", "x1", "x2"]], train["y"])
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", train)
        await ledger.put("test_data", test)
        await ledger.put("model", model)

    asyncio.run(_setup())
    return ledger


async def _read_report(ledger: StateLedger) -> dict[str, Any]:
    return await ledger.get("eval_report")


class TestBinaryClassification:
    def test_emits_confusion_matrix_and_per_class(self) -> None:
        ledger = _binary_setup()
        result = asyncio.run(
            eval_report(
                ledger,
                EvalReportParams(model="model", target_col="y"),
            )
        )
        assert "Error:" not in result.message
        report = asyncio.run(_read_report(ledger))
        assert report["task"] == "classification"
        assert report["classes"] == [0, 1]
        # 2x2 confusion matrix.
        cm = report["confusion_matrix"]
        assert len(cm) == 2
        assert len(cm[0]) == 2
        # Per-class breakdown for each class.
        assert "0" in report["per_class"]
        assert "1" in report["per_class"]
        for key in ("precision", "recall", "f1", "support"):
            assert key in report["per_class"]["0"]
        # Message includes a confusion matrix heading.
        assert "Confusion matrix" in result.message
        assert "Per-class breakdown" in result.message

    def test_emits_roc_pr_calibration(self) -> None:
        ledger = _binary_setup()
        asyncio.run(
            eval_report(
                ledger,
                EvalReportParams(model="model", target_col="y"),
            )
        )
        report = asyncio.run(_read_report(ledger))
        # ROC and PR curves with downsampled arrays + AUC scalars.
        roc = report["roc_curve"]
        assert roc is not None
        assert "fpr" in roc
        assert "tpr" in roc
        assert "thresholds" in roc
        assert 0.0 <= roc["auc"] <= 1.0
        assert len(roc["fpr"]) == len(roc["tpr"])
        assert len(roc["tpr"]) == len(roc["thresholds"])
        pr = report["pr_curve"]
        assert pr is not None
        assert "precision" in pr
        assert "recall" in pr
        # Calibration on binary.
        cal = report["calibration_curve"]
        assert cal is not None
        assert "expected" in cal
        assert "observed" in cal
        assert "brier_score" in report

    def test_curve_downsampling_caps_points(self) -> None:
        ledger = _binary_setup()
        asyncio.run(
            eval_report(
                ledger,
                EvalReportParams(
                    model="model",
                    target_col="y",
                    max_curve_points=20,
                ),
            )
        )
        report = asyncio.run(_read_report(ledger))
        roc = report["roc_curve"]
        assert len(roc["fpr"]) <= 20


class TestMulticlassClassification:
    def test_emits_per_class_roc(self) -> None:
        ledger = _multiclass_setup()
        result = asyncio.run(
            eval_report(
                ledger,
                EvalReportParams(model="model", target_col="y"),
            )
        )
        assert "Error:" not in result.message
        report = asyncio.run(_read_report(ledger))
        assert report["task"] == "classification"
        assert len(report["classes"]) == 3
        # Per-class ROC + PR curves, no calibration (multiclass).
        assert "per_class" in report["roc_curve"]
        assert "per_class" in report["pr_curve"]
        assert report["calibration_curve"] is None
        # ROC AUC per class.
        for v in report["roc_curve"]["per_class"].values():
            assert 0.0 <= v["auc"] <= 1.0


class TestRegression:
    def test_emits_residual_stats_and_qq(self) -> None:
        ledger = _regression_setup()
        result = asyncio.run(
            eval_report(
                ledger,
                EvalReportParams(model="model", target_col="y"),
            )
        )
        assert "Error:" not in result.message
        report = asyncio.run(_read_report(ledger))
        assert report["task"] == "regression"
        # Core regression metrics.
        assert "rmse" in report
        assert report["rmse"] > 0
        assert "mae" in report
        assert report["mae"] > 0
        assert "r2" in report
        # Residual moments.
        r = report["residuals"]
        for key in ("mean", "std", "skew", "kurtosis"):
            assert key in r
        # Absolute residual quartiles.
        aq = report["abs_residual_quartiles"]
        for key in ("p25", "p50", "p75", "p95", "p99"):
            assert key in aq
        # QQ calibration.
        qq = report["calibration_qq"]
        assert len(qq["probabilities"]) == len(qq["expected"]) == len(qq["observed"])
        # Message references residuals and QQ.
        assert "Residuals" in result.message
        assert "Quantile-quantile calibration" in result.message


class TestValidation:
    def test_rejects_missing_test_data(self) -> None:
        ledger = StateLedger()
        model = LGBMClassifier(n_estimators=5, verbose=-1).fit(
            pd.DataFrame({"x": [1, 2, 3, 4]}),
            pd.Series([0, 0, 1, 1]),
        )

        async def _setup() -> None:
            await ledger.put("model", model)

        asyncio.run(_setup())
        result = asyncio.run(
            eval_report(
                ledger,
                EvalReportParams(model="model", target_col="y"),
            )
        )
        assert "Error:" in result.message
        assert "test_data" in result.message

    def test_rejects_missing_target_column(self) -> None:
        ledger = _binary_setup()
        result = asyncio.run(
            eval_report(
                ledger,
                EvalReportParams(model="model", target_col="not_a_column"),
            )
        )
        assert "Error:" in result.message
        assert "not_a_column" in result.message
