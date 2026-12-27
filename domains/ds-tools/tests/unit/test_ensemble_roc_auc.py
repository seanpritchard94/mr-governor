"""Tests that stack_models / blend_models / calc_metrics on a stacking
bundle all compute the configured target metric (especially roc_auc)
instead of silently zeroing out.

The 2026-05-20-03-09-36 F1 pit-stop run had stack_models report
``roc_auc=0.0000`` because compute_report_metrics requires y_proba and
the stacking scoring path passed class labels only. The LLM read 0.0
as a catastrophic failure and stopped trying to ensemble. blend_models
had the same shape, it hardcoded accuracy / balanced_accuracy and
ignored the configured roc_auc target.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from governor_ds_tools.schemas import (
    BlendModelsParams,
    CalcMetricsParams,
    StackModelsParams,
)
from governor_ds_tools.tools.classification import (
    blend_models,
    stack_models,
)
from governor_ds_tools.tools.evaluation import (
    _predict_stacking_bundle_proba,
    _stacking_meta_features,
    calc_metrics,
)
from governor_mcp_kit.ledger import StateLedger


def _imbalanced_binary_dataset(n: int = 800, minority_frac: float = 0.3) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_pos = int(n * minority_frac)
    y = np.concatenate([np.ones(n_pos), np.zeros(n - n_pos)]).astype(int)
    rng.shuffle(y)
    x = rng.normal(size=(n, 3)) + y[:, None] * 0.6
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "target": y})


def _ledger_with_models(metric: str) -> StateLedger:
    df = _imbalanced_binary_dataset()
    # Pre-train two models on the dataset so stack/blend have something
    # to compose. Using two libraries (XGB + LightGBM) so error
    # profiles diverge enough for the ensemble to be meaningful.
    feats = ["x0", "x1", "x2"]
    m1 = XGBClassifier(n_estimators=20, max_depth=3, random_state=42).fit(
        df[feats],
        df["target"],
    )
    m2 = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
        df[feats],
        df["target"],
    )
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("test_data", df.iloc[:200].copy())
        await ledger.put("model_xgboost", m1)
        await ledger.put("model_lightgbm", m2)
        await ledger.put("_config_target_metric", metric)

    asyncio.run(_setup())
    return ledger


class TestStackModels:
    def test_stack_models_returns_nonzero_roc_auc(self) -> None:
        ledger = _ledger_with_models(metric="roc_auc")
        result = asyncio.run(
            stack_models(
                ledger,
                StackModelsParams(
                    models=["model_xgboost", "model_lightgbm"],
                    dataset="dataset",
                    target_col="target",
                    cv=3,
                ),
            )
        )
        assert "Error:" not in result.message
        assert "roc_auc" in result.message
        assert "0.0000" not in result.message, (
            f"stack_models scored as 0.0, should be > 0 with y_proba "
            f"flowing through. Message: {result.message!r}"
        )
        # The stored metric must be a real number > 0.5 on this
        # noisy-but-learnable dataset.
        assert result.metrics is not None
        score = result.metrics.get("roc_auc")
        assert score is not None
        assert score > 0.5

    def test_stack_models_still_reports_accuracy_when_configured(self) -> None:
        ledger = _ledger_with_models(metric="accuracy")
        result = asyncio.run(
            stack_models(
                ledger,
                StackModelsParams(
                    models=["model_xgboost", "model_lightgbm"],
                    dataset="dataset",
                    target_col="target",
                    cv=3,
                ),
            )
        )
        assert "Error:" not in result.message
        assert "accuracy" in result.message


class TestBlendModels:
    def test_blend_models_returns_roc_auc_when_configured(self) -> None:
        ledger = _ledger_with_models(metric="roc_auc")
        result = asyncio.run(
            blend_models(
                ledger,
                BlendModelsParams(
                    models=["model_xgboost", "model_lightgbm"],
                    dataset="dataset",
                    target_col="target",
                ),
            )
        )
        assert "Error:" not in result.message
        assert "roc_auc" in result.message
        assert result.metrics is not None
        score = result.metrics.get("roc_auc")
        assert score is not None
        assert score > 0.5

    def test_blend_models_falls_back_to_accuracy_default(self) -> None:
        # No configured target metric, blend should use the
        # classification default (accuracy) via _resolve_winning_metric.
        df = _imbalanced_binary_dataset()
        feats = ["x0", "x1", "x2"]
        m1 = XGBClassifier(n_estimators=20, max_depth=3, random_state=42).fit(
            df[feats],
            df["target"],
        )
        m2 = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
            df[feats],
            df["target"],
        )
        ledger = StateLedger()

        async def _setup() -> None:
            await ledger.put("dataset", df)
            await ledger.put("test_data", df.iloc[:200].copy())
            await ledger.put("model_xgboost", m1)
            await ledger.put("model_lightgbm", m2)

        asyncio.run(_setup())
        result = asyncio.run(
            blend_models(
                ledger,
                BlendModelsParams(
                    models=["model_xgboost", "model_lightgbm"],
                    dataset="dataset",
                    target_col="target",
                ),
            )
        )
        assert "Error:" not in result.message
        assert "accuracy" in result.message


class TestCalcMetricsOnStackingBundle:
    def test_calc_metrics_reports_roc_auc_on_stacking_bundle(self) -> None:
        # Build a stack, then run calc_metrics against the resulting
        # bundle and verify roc_auc is computed (not silently dropped).
        ledger = _ledger_with_models(metric="roc_auc")
        asyncio.run(
            stack_models(
                ledger,
                StackModelsParams(
                    models=["model_xgboost", "model_lightgbm"],
                    dataset="dataset",
                    target_col="target",
                    cv=3,
                ),
            )
        )
        # stack_models writes the bundle to 'stacked_model' AND 'model'.
        result = asyncio.run(
            calc_metrics(
                ledger,
                CalcMetricsParams(model="stacked_model", target_col="target"),
            )
        )
        assert "Error:" not in result.message
        assert "roc_auc" in result.message
        assert "Target metric (roc_auc): N/A" not in result.message


def test_predict_stacking_bundle_proba_returns_probabilities() -> None:
    ledger = _ledger_with_models(metric="roc_auc")
    asyncio.run(
        stack_models(
            ledger,
            StackModelsParams(
                models=["model_xgboost", "model_lightgbm"],
                dataset="dataset",
                target_col="target",
                cv=3,
            ),
        )
    )

    async def _read_bundle() -> object:
        return await ledger.get("stacked_model")

    bundle = asyncio.run(_read_bundle())
    df = _imbalanced_binary_dataset().iloc[:100]
    x = df[["x0", "x1", "x2"]]
    proba = _predict_stacking_bundle_proba(bundle, x)
    arr = np.asarray(proba)
    assert arr.ndim == 2
    assert arr.shape == (100, 2)
    # Probabilities sum to ~1 per row.
    assert np.allclose(arr.sum(axis=1), 1.0, atol=1e-5)
    # The meta-feature shape is consistent regardless of which path.
    meta_features = _stacking_meta_features(bundle, x)
    assert meta_features.shape == (100, 2 * 2)  # 2 base models * 2 classes
