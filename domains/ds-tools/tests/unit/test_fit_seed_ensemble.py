"""Tests for the fit_seed_ensemble tool.

Seed-blending trains N copies of the same architecture with different
random_states and averages their predict_proba outputs. The expected
behavior:

- ``model`` and ``model_seed_ensemble`` are stored as a bundle dict
  with ``mode='seed_ensemble'`` so calc_metrics / eval_report can
  dispatch the new shape.
- Bases differ across seeds (variance reduction only works when the
  individual bases aren't identical).
- predict_proba of the ensemble matches the manual mean over base
  predict_probas.
- calc_metrics and eval_report transparently consume the bundle.
- stack_models refuses a bundle component upfront with a clear error
  rather than crashing inside its CV loop.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import (
    CalcMetricsParams,
    EvalReportParams,
    FitSeedEnsembleParams,
    ResampleParams,
    StackModelsParams,
)
from governor_ds_tools.tools.classification import (
    fit_seed_ensemble,
    stack_models,
)
from governor_ds_tools.tools.evaluation import (
    _is_seed_ensemble,
    _is_stacking_bundle,
    _predict_seed_ensemble,
    _predict_seed_ensemble_proba,
    calc_metrics,
    eval_report,
)
from governor_ds_tools.tools.feature_eng import resample
from governor_mcp_kit.ledger import StateLedger


def _imbalanced_binary_dataset(n: int = 800, minority_frac: float = 0.2) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_pos = int(n * minority_frac)
    y = np.concatenate([np.ones(n_pos), np.zeros(n - n_pos)]).astype(int)
    rng.shuffle(y)
    x = rng.normal(size=(n, 3)) + y[:, None] * 0.5
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "target": y})


def _ledger_with(df: pd.DataFrame, metric: str = "roc_auc") -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("_config_target_metric", metric)

    asyncio.run(_setup())
    # Establish a held-out split the way fit_* does in the workflow.
    asyncio.run(
        resample(
            ledger,
            ResampleParams(
                dataset="dataset",
                target_col="target",
                method="random_oversample",
                override_size_gate=True,
            ),
        )
    )
    return ledger


def _read_bundle(ledger: StateLedger, key: str = "model_seed_ensemble") -> dict[str, Any]:
    async def _get() -> dict[str, Any]:
        return await ledger.get(key)

    return asyncio.run(_get())


class TestBundleShape:
    def test_lightgbm_ensemble_stores_bundle_with_n_bases(self) -> None:
        df = _imbalanced_binary_dataset()
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_seed_ensemble(
                ledger,
                FitSeedEnsembleParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="lightgbm",
                    n_seeds=3,
                    params={"n_estimators": 20},
                ),
            )
        )
        assert "Error:" not in result.message
        bundle = _read_bundle(ledger)
        assert _is_seed_ensemble(bundle)
        assert not _is_stacking_bundle(bundle)
        assert len(bundle["base_models"]) == 3
        assert bundle["is_classification"] is True
        assert bundle["n_classes"] == 2
        assert bundle["model_type"] == "lightgbm"
        assert bundle["seeds"] == [42, 43, 44]
        # feature_names_in_ exposed for schema-check parity with single fits.
        assert "feature_names_in_" in bundle

    def test_xgboost_ensemble_seeds_produce_different_models(self) -> None:
        df = _imbalanced_binary_dataset()
        ledger = _ledger_with(df)
        asyncio.run(
            fit_seed_ensemble(
                ledger,
                FitSeedEnsembleParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="xgboost",
                    n_seeds=3,
                    # XGBoost is deterministic on full data; seed-based
                    # variance requires sub-sampling. This is the regime
                    # where seed-blending actually pays off in practice:
                    # the canonical Kaggle setup includes subsample &
                    # colsample_bytree < 1.0.
                    params={
                        "n_estimators": 20,
                        "max_depth": 3,
                        "subsample": 0.8,
                        "colsample_bytree": 0.8,
                    },
                ),
            )
        )
        bundle = _read_bundle(ledger)
        # Different seeds should produce different probabilities on the
        # same input, otherwise the ensemble degenerates to a single
        # model and variance reduction is impossible.
        x_test = pd.DataFrame(
            {
                "x0": [0.5, -0.5, 0.1],
                "x1": [0.2, 0.7, -0.3],
                "x2": [-0.1, 0.4, 0.8],
            }
        )
        per_base_proba = [base.predict_proba(x_test) for base in bundle["base_models"]]
        # At least one pair of bases should disagree by > 0 on some row.
        max_diff = max(
            np.abs(per_base_proba[i] - per_base_proba[j]).max()
            for i in range(3)
            for j in range(i + 1, 3)
        )
        assert max_diff > 0.0, (
            "All seed-clones produced identical probabilities, the "
            "per-seed random_state isn't taking effect."
        )


class TestPredictionHelpers:
    def test_predict_seed_ensemble_proba_equals_mean_of_bases(self) -> None:
        df = _imbalanced_binary_dataset()
        ledger = _ledger_with(df)
        asyncio.run(
            fit_seed_ensemble(
                ledger,
                FitSeedEnsembleParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="lightgbm",
                    n_seeds=4,
                    params={"n_estimators": 15},
                ),
            )
        )
        bundle = _read_bundle(ledger)
        x_test = df[["x0", "x1", "x2"]].iloc[:50]
        proba = _predict_seed_ensemble_proba(bundle, x_test)
        manual = np.mean(
            [base.predict_proba(x_test) for base in bundle["base_models"]],
            axis=0,
        )
        np.testing.assert_allclose(np.asarray(proba), manual, atol=1e-8)

    def test_predict_seed_ensemble_returns_argmax_class(self) -> None:
        df = _imbalanced_binary_dataset()
        ledger = _ledger_with(df)
        asyncio.run(
            fit_seed_ensemble(
                ledger,
                FitSeedEnsembleParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="lightgbm",
                    n_seeds=3,
                    params={"n_estimators": 15},
                ),
            )
        )
        bundle = _read_bundle(ledger)
        x_test = df[["x0", "x1", "x2"]].iloc[:50]
        preds = _predict_seed_ensemble(bundle, x_test)
        proba = _predict_seed_ensemble_proba(bundle, x_test)
        expected = bundle["base_models"][0].classes_[np.argmax(proba, axis=1)]
        np.testing.assert_array_equal(np.asarray(preds), expected)


class TestDownstreamDispatchers:
    def test_calc_metrics_handles_seed_ensemble_bundle(self) -> None:
        df = _imbalanced_binary_dataset()
        ledger = _ledger_with(df, metric="roc_auc")
        asyncio.run(
            fit_seed_ensemble(
                ledger,
                FitSeedEnsembleParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="lightgbm",
                    n_seeds=3,
                    params={"n_estimators": 15},
                ),
            )
        )
        result = asyncio.run(
            calc_metrics(
                ledger,
                CalcMetricsParams(
                    model="model_seed_ensemble",
                    target_col="target",
                ),
            )
        )
        assert "Error:" not in result.message, result.message
        # roc_auc on a 3-seed LightGBM should be > random
        assert "roc_auc" in result.message
        assert "Target metric (roc_auc): N/A" not in result.message

    def test_eval_report_handles_seed_ensemble_bundle(self) -> None:
        df = _imbalanced_binary_dataset()
        ledger = _ledger_with(df, metric="roc_auc")
        asyncio.run(
            fit_seed_ensemble(
                ledger,
                FitSeedEnsembleParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="lightgbm",
                    n_seeds=3,
                    params={"n_estimators": 15},
                ),
            )
        )
        result = asyncio.run(
            eval_report(
                ledger,
                EvalReportParams(
                    model="model_seed_ensemble",
                    target_col="target",
                ),
            )
        )
        assert "Error:" not in result.message
        # Should produce a real ROC curve + calibration since this is binary
        # and predict_proba is available via the helper.
        assert "Confusion matrix" in result.message
        assert "ROC AUC" in result.message or "roc_auc" in result.message


class TestStackModelsRefusesBundle:
    def test_stack_models_refuses_seed_ensemble_component(self) -> None:
        df = _imbalanced_binary_dataset()
        ledger = _ledger_with(df, metric="roc_auc")
        # Build a seed ensemble, this stores under 'model_seed_ensemble'.
        asyncio.run(
            fit_seed_ensemble(
                ledger,
                FitSeedEnsembleParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="lightgbm",
                    n_seeds=3,
                    params={"n_estimators": 10},
                ),
            )
        )
        result = asyncio.run(
            stack_models(
                ledger,
                StackModelsParams(
                    models=["model_seed_ensemble"],
                    dataset="dataset",
                    target_col="target",
                    cv=3,
                ),
            )
        )
        assert "Error:" in result.message
        # Surfaces the bundle kind so the LLM can react.
        assert "seed ensemble" in result.message


class TestValidation:
    @pytest.mark.parametrize("n_seeds", [1, 0, 21, 100])
    def test_rejects_n_seeds_out_of_range(self, n_seeds: int) -> None:
        df = _imbalanced_binary_dataset()
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_seed_ensemble(
                ledger,
                FitSeedEnsembleParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="lightgbm",
                    n_seeds=n_seeds,
                    params={"n_estimators": 10},
                ),
            )
        )
        assert "Error:" in result.message
        assert "n_seeds" in result.message

    def test_rejects_reserved_train_data_dataset(self) -> None:
        df = _imbalanced_binary_dataset()
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_seed_ensemble(
                ledger,
                FitSeedEnsembleParams(
                    dataset="train_data",
                    target_col="target",
                    model_type="lightgbm",
                    n_seeds=3,
                    params={"n_estimators": 10},
                ),
            )
        )
        assert "Error:" in result.message
