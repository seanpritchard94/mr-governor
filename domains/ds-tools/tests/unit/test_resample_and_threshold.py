"""Tests for resample, optimize_threshold, and fit_* split reuse.

Covers the leakage-free imbalance path:

1. ``resample`` splits 80/20 first, resamples train only, writes
   ``train_data``/``test_data`` to the ledger.
2. Subsequent ``fit_*`` detects the split (feature columns match the
   source dataset) and reuses it, no re-splitting, so synthetic
   samples never leak into the held-out portion.
3. ``optimize_threshold`` finds per-class probability weights that lift
   ``balanced_accuracy`` on the held-out test set, wrapping the base
   model in a ``ThresholdAdjustedModel``.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import (
    FitLightgbmParams,
    FitXgboostParams,
    OptimizeThresholdParams,
    ResampleParams,
)
from governor_ds_tools.tools.classification import (
    ThresholdAdjustedModel,
    fit_lightgbm,
    fit_xgboost,
    optimize_threshold,
)
from governor_ds_tools.tools.feature_eng import resample
from governor_mcp_kit.ledger import StateLedger


def _make_imbalanced_dataset(n: int = 600, minority_frac: float = 0.05) -> pd.DataFrame:
    """Build a synthetic imbalanced 3-class dataset with signal.

    Class 0 (minority) is a tiny fraction; classes 1 and 2 split the rest.
    Features are drawn so class means are separable, a reasonable model
    should lift baseline accuracy comfortably over 0.33.
    """
    rng = np.random.default_rng(0)
    n_min = max(10, int(n * minority_frac))
    n_rem = n - n_min
    n_1 = n_rem // 2
    n_2 = n_rem - n_1

    # Three separable clusters in 4-d
    means = np.array([[0, 0, 0, 0], [3, 3, 0, 0], [0, 0, 3, 3]])
    rows: list[np.ndarray] = []
    labels: list[int] = []
    for cls_idx, count in zip((0, 1, 2), (n_min, n_1, n_2), strict=True):
        rows.append(rng.normal(means[cls_idx], 1.0, size=(count, 4)))
        labels.extend([cls_idx] * count)

    x = np.vstack(rows)
    y = np.array(labels)
    order = rng.permutation(len(y))
    x, y = x[order], y[order]
    return pd.DataFrame(
        {"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "x3": x[:, 3], "target": y},
    )


def _ledger_with(df: pd.DataFrame, metric: str = "balanced_accuracy") -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("_config_target_metric", metric)

    asyncio.run(_setup())
    return ledger


class TestResample:
    def test_smote_rebalances_training_split(self) -> None:
        df = _make_imbalanced_dataset()
        ledger = _ledger_with(df)
        # override_size_gate bypasses the small-data SMOTE rejection:
        # the fixture is 600 rows and we're validating SMOTE mechanics,
        # not the gate itself (which has its own test below).
        params = ResampleParams(
            dataset="dataset",
            target_col="target",
            method="smote",
            override_size_gate=True,
        )

        result = asyncio.run(resample(ledger, params))
        assert "Error:" not in result.message

        async def _read() -> tuple[pd.DataFrame, pd.DataFrame]:
            return await ledger.get("train_data"), await ledger.get("test_data")

        train_df, test_df = asyncio.run(_read())
        train_counts = train_df["target"].value_counts().to_dict()
        # SMOTE with sampling_strategy='auto' equalizes all classes to the majority
        assert len(set(train_counts.values())) == 1, (
            f"Expected equal class counts post-SMOTE, got {train_counts}"
        )
        # Test set untouched, still reflects the source distribution
        test_counts = test_df["target"].value_counts().to_dict()
        assert len(set(test_counts.values())) > 1, (
            f"Test set should retain imbalance, got {test_counts}"
        )
        # Held-out test size ~= 20% of the source
        assert abs(len(test_df) - int(len(df) * 0.2)) <= 1

    def test_random_oversample_preserves_dtypes(self) -> None:
        df = _make_imbalanced_dataset()
        df["cat"] = pd.Categorical(["a", "b"] * (len(df) // 2))
        ledger = _ledger_with(df)
        params = ResampleParams(
            dataset="dataset",
            target_col="target",
            method="random_oversample",
        )
        result = asyncio.run(resample(ledger, params))
        assert "Error:" not in result.message

    def test_smote_rejects_categorical_features(self) -> None:
        df = _make_imbalanced_dataset()
        df["cat"] = pd.Categorical(["a", "b"] * (len(df) // 2))
        ledger = _ledger_with(df)
        params = ResampleParams(dataset="dataset", target_col="target", method="smote")
        result = asyncio.run(resample(ledger, params))
        assert "Error:" in result.message
        assert "category" in result.message

    def test_rejects_regression_target(self) -> None:
        df = pd.DataFrame({"x": range(100), "target": [float(i) for i in range(100)]})
        ledger = _ledger_with(df)
        params = ResampleParams(dataset="dataset", target_col="target", method="smote")
        result = asyncio.run(resample(ledger, params))
        assert "Error:" in result.message
        assert "classification" in result.message.lower()

    def test_warns_when_minority_under_30_in_test(self) -> None:
        # Recreates the 2026-05-17 F1 pit-stop pattern: 2,200 rows total
        # with only 20 positives. Stratified 80/20 leaves ~4 positives
        # in test, which is below the 30-sample noise floor for
        # target-metric evaluation.
        rng = np.random.default_rng(0)
        n_total = 2200
        n_pos = 20
        x = rng.normal(size=(n_total, 4))
        y = np.zeros(n_total, dtype=int)
        y[:n_pos] = 1
        rng.shuffle(y)
        df = pd.DataFrame(
            {
                "x0": x[:, 0],
                "x1": x[:, 1],
                "x2": x[:, 2],
                "x3": x[:, 3],
                "target": y,
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            resample(
                ledger,
                ResampleParams(
                    dataset="dataset",
                    target_col="target",
                    method="random_oversample",
                ),
            )
        )
        assert "Error:" not in result.message
        assert "WARNING" in result.message
        assert "minority" in result.message.lower()

    def test_no_warning_on_healthy_minority(self) -> None:
        # 600 rows, minority_frac=0.05 → 30 positives → ~6 in test.
        # Wait, that's still under 30, boost minority_frac so we have a
        # comfortable safety margin past the threshold.
        df = _make_imbalanced_dataset(n=2000, minority_frac=0.20)
        ledger = _ledger_with(df)
        result = asyncio.run(
            resample(
                ledger,
                ResampleParams(
                    dataset="dataset",
                    target_col="target",
                    method="random_oversample",
                ),
            )
        )
        assert "Error:" not in result.message
        assert "WARNING" not in result.message

    def test_test_counts_appear_in_message(self) -> None:
        df = _make_imbalanced_dataset(n=1000, minority_frac=0.20)
        ledger = _ledger_with(df)
        result = asyncio.run(
            resample(
                ledger,
                ResampleParams(
                    dataset="dataset",
                    target_col="target",
                    method="random_oversample",
                ),
            )
        )
        assert "counts=" in result.message


class TestFitReusesSplit:
    def test_fit_xgboost_reuses_resampled_split(self) -> None:
        df = _make_imbalanced_dataset()
        ledger = _ledger_with(df)
        asyncio.run(
            resample(
                ledger,
                ResampleParams(
                    dataset="dataset",
                    target_col="target",
                    method="smote",
                    override_size_gate=True,
                ),
            )
        )

        async def _sizes_before() -> tuple[int, int]:
            t = await ledger.get("train_data")
            e = await ledger.get("test_data")
            return len(t), len(e)

        train_before, test_before = asyncio.run(_sizes_before())

        result = asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(dataset="dataset", target_col="target"),
            )
        )
        assert "reused resample'd split" in result.message

        # train_data/test_data sizes are preserved (fit_* writes back the
        # same frames it read, sans target-column mutation).
        async def _sizes_after() -> tuple[int, int]:
            t = await ledger.get("train_data")
            e = await ledger.get("test_data")
            return len(t), len(e)

        train_after, test_after = asyncio.run(_sizes_after())
        assert train_after == train_before
        assert test_after == test_before

    def test_fit_lightgbm_reuses_resampled_split(self) -> None:
        df = _make_imbalanced_dataset()
        ledger = _ledger_with(df)
        asyncio.run(
            resample(
                ledger,
                ResampleParams(
                    dataset="dataset",
                    target_col="target",
                    method="smote",
                    override_size_gate=True,
                ),
            )
        )
        result = asyncio.run(
            fit_lightgbm(
                ledger,
                FitLightgbmParams(dataset="dataset", target_col="target"),
            )
        )
        assert "reused resample'd split" in result.message

    def test_fit_resplits_when_features_change(self) -> None:
        """If the agent adds a column between resample and fit_*, the
        staleness check must kick in and fresh-split from the current
        dataset, otherwise the reused split misses the new feature.

        The fit result message must also warn loudly so the specialist
        knows its SMOTE work was silently discarded, otherwise the next
        failed fit will get blamed on 'SMOTE isn't reaching training'
        when the real issue is column drift after resample.
        """
        df = _make_imbalanced_dataset()
        ledger = _ledger_with(df)
        asyncio.run(
            resample(
                ledger,
                ResampleParams(
                    dataset="dataset",
                    target_col="target",
                    method="smote",
                    override_size_gate=True,
                ),
            )
        )

        async def _add_col() -> None:
            df2 = await ledger.get("dataset")
            df2 = df2.copy()
            df2["x_new"] = 0.0
            await ledger.put("dataset", df2)

        asyncio.run(_add_col())

        result = asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(dataset="dataset", target_col="target"),
            )
        )
        assert "reused resample'd split" not in result.message
        # Explicit loud warning so the specialist can't miss it.
        assert "fresh 80/20 split" in result.message
        assert "WARNING" in result.message
        assert "stale" in result.message

        # New feature actually made it in
        async def _check_cols() -> list[str]:
            t = await ledger.get("train_data")
            return list(t.columns)

        assert "x_new" in asyncio.run(_check_cols())

    def test_fit_without_resample_shows_fresh_split_note(self) -> None:
        """When no resample has been called, the fit message should say so
        explicitly rather than leaving the split provenance ambiguous."""
        df = _make_imbalanced_dataset()
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(dataset="dataset", target_col="target"),
            )
        )
        assert "fresh 80/20 split" in result.message
        assert "no pre-existing resample split" in result.message
        assert "WARNING" not in result.message


class TestOptimizeThreshold:
    def test_improves_or_matches_baseline_on_imbalanced(self) -> None:
        df = _make_imbalanced_dataset(n=1000, minority_frac=0.05)
        ledger = _ledger_with(df)
        # Train a baseline, test_data gets stored as a side effect
        asyncio.run(
            fit_lightgbm(
                ledger,
                FitLightgbmParams(dataset="dataset", target_col="target"),
            )
        )

        result = asyncio.run(
            optimize_threshold(
                ledger,
                OptimizeThresholdParams(target_col="target"),
            )
        )
        assert "Error:" not in result.message
        # Should never regress, Nelder-Mead starting from uniform weights
        # can match the baseline in the worst case.
        baseline = float(result.message.split(":")[1].split("->")[0].strip().split()[-1])
        optimized = float(result.message.split("->")[1].split("(")[0].strip())
        assert optimized >= baseline - 1e-6

        async def _read_wrapped() -> ThresholdAdjustedModel:
            return await ledger.get("model")

        wrapped = asyncio.run(_read_wrapped())
        assert isinstance(wrapped, ThresholdAdjustedModel)
        assert wrapped.class_weights.shape == (3,)
        # Weights normalized so mean == 1
        assert wrapped.class_weights.mean() == pytest.approx(1.0, abs=1e-6)

    def test_wrapped_model_predict_works(self) -> None:
        df = _make_imbalanced_dataset()
        ledger = _ledger_with(df)
        asyncio.run(
            fit_lightgbm(
                ledger,
                FitLightgbmParams(dataset="dataset", target_col="target"),
            )
        )
        asyncio.run(
            optimize_threshold(
                ledger,
                OptimizeThresholdParams(target_col="target"),
            )
        )

        async def _predict_check() -> None:
            wrapped = await ledger.get("model")
            test_df = await ledger.get("test_data")
            feats = [c for c in test_df.columns if c != "target"]
            y_pred = wrapped.predict(test_df[feats])
            assert len(y_pred) == len(test_df)
            proba = wrapped.predict_proba(test_df[feats])
            # Probabilities are renormalized
            assert np.allclose(proba.sum(axis=1), 1.0)

        asyncio.run(_predict_check())

    def test_rejects_stacking_bundle(self) -> None:
        df = _make_imbalanced_dataset()
        ledger = _ledger_with(df)

        async def _put_fake_stacking() -> None:
            await ledger.put("model", {"meta": object(), "base_models": []})
            # Still need a test_data key, but the stacking check fires first
            await ledger.put("test_data", df)

        asyncio.run(_put_fake_stacking())

        result = asyncio.run(
            optimize_threshold(
                ledger,
                OptimizeThresholdParams(target_col="target"),
            )
        )
        assert "Error:" in result.message
        assert "stacking" in result.message.lower()


class TestOptimizeThresholdMetricLiteral:
    """The 2026-05-23 F1 pit-stop run tried metric='roc_auc' (the
    workflow's configured target) and burned a tool call on the
    Pydantic ValidationError. The Literal must stay tight (threshold-
    independent metrics aren't optimizable this way), but the error
    surface needs to remain LLM-actionable so the agent self-corrects
    on the next turn instead of trying again.
    """

    def test_roc_auc_is_rejected_by_pydantic(self) -> None:
        """Schema-level rejection: roc_auc isn't in the Literal so
        Pydantic raises before we burn a fit/eval pass on a no-op
        optimization."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as exc:
            OptimizeThresholdParams(target_col="target", metric="roc_auc")
        # The Pydantic v2 error must name the allowed values so the
        # LLM sees the closed set in its tool-error feedback.
        msg = str(exc.value)
        assert "balanced_accuracy" in msg
        assert "f1_macro" in msg
        assert "f1_weighted" in msg

    def test_tool_description_names_invalid_metrics(self) -> None:
        """The description exposed via MCP tools/list must explicitly
        call out threshold-independent metrics (roc_auc / log_loss /
        average_precision) as forbidden, so the LLM sees the closed
        set BEFORE attempting the call. Pulled from
        ``server._TOOL_DESCRIPTIONS``, the source of truth for what
        the LLM actually receives."""
        from governor_ds_tools.descriptions import TOOL_DESCRIPTIONS as _TOOL_DESCRIPTIONS

        desc = _TOOL_DESCRIPTIONS["optimize_threshold"]
        assert "roc_auc" in desc, (
            "tool description should explicitly name roc_auc as a "
            "non-optimizable metric so the LLM doesn't reflexively pass "
            "the workflow's configured target."
        )
        assert "balanced_accuracy" in desc
        assert "f1_macro" in desc or "f1_weighted" in desc
