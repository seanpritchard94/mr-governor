"""Tests for the post-heart-disease follow-up guards and new tools.

Covers:

- SMOTE size gate in ``resample`` (+ override flag).
- ``detect_sentinels`` reports without mutating.
- ``binarize_target`` (gt_zero and custom rules).
- Stale-model gate: FE mutation flags ``best_model`` stale; model-
  consuming tools reject it; fitting a fresh model clears the flag.
- CV-on-resampled refusal in ``grid_search``/``optuna_search``/``cross_val``.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import (
    AddBinnedFeatureParams,
    AddMissingIndicatorParams,
    BinarizeTargetParams,
    CreateInteractionTermParams,
    DetectSentinelsParams,
    DropColsParams,
    ImputeKnnParams,
    ImputeNullsParams,
    ReplaceValuesParams,
    ResampleParams,
)
from governor_ds_tools.tools._helpers import (
    clear_best_model_stale_flag,
    get_best_model_stale_reason,
    mark_best_model_stale,
    reject_if_best_model_stale,
    reject_if_cv_on_resampled,
)
from governor_ds_tools.tools.cleaning import (
    binarize_target,
    drop_columns,
    impute_knn,
    impute_nulls,
    replace_values,
)
from governor_ds_tools.tools.eda import detect_sentinels
from governor_ds_tools.tools.feature_eng import (
    add_binned_feature,
    add_missing_indicator,
    create_interaction_term,
    resample,
)
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_setup())
    return ledger


def _imbalanced(n: int = 600, minority_frac: float = 0.05) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_min = max(10, int(n * minority_frac))
    n_rem = n - n_min
    n_1 = n_rem // 2
    n_2 = n_rem - n_1
    means = np.array([[0, 0, 0, 0], [3, 3, 0, 0], [0, 0, 3, 3]])
    rows, labels = [], []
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


# ---------------------------------------------------------------------------
# SMOTE size gate
# ---------------------------------------------------------------------------


class TestSmoteSizeGate:
    def test_rejects_small_training_split(self) -> None:
        df = _imbalanced(n=600)
        ledger = _ledger_with(df)
        params = ResampleParams(dataset="dataset", target_col="target", method="smote")
        result = asyncio.run(resample(ledger, params))
        assert "Error:" in result.message
        assert "SMOTE refused on small training data" in result.message
        assert "random_oversample" in result.message

    def test_override_bypasses_gate(self) -> None:
        df = _imbalanced(n=600)
        ledger = _ledger_with(df)
        params = ResampleParams(
            dataset="dataset",
            target_col="target",
            method="smote",
            override_size_gate=True,
        )
        result = asyncio.run(resample(ledger, params))
        assert "Error:" not in result.message
        assert "Resampled training split" in result.message

    def test_random_oversample_unaffected(self) -> None:
        df = _imbalanced(n=600)
        ledger = _ledger_with(df)
        params = ResampleParams(
            dataset="dataset",
            target_col="target",
            method="random_oversample",
        )
        result = asyncio.run(resample(ledger, params))
        assert "Error:" not in result.message


# ---------------------------------------------------------------------------
# detect_sentinels
# ---------------------------------------------------------------------------


class TestDetectSentinels:
    def test_numeric_zero_surfaced(self) -> None:
        # 20 rows where chol=0 in 5 (25%), above the 1% floor.
        df = pd.DataFrame(
            {
                "chol": [0] * 5 + list(range(100, 115)),
                "age": list(range(40, 60)),
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            detect_sentinels(ledger, DetectSentinelsParams(dataset="dataset")),
        )
        assert "chol" in result.message
        assert "0" in result.message
        assert "25.0%" in result.message

    def test_string_question_mark_surfaced(self) -> None:
        df = pd.DataFrame({"thal": ["?"] * 10 + ["3"] * 10})
        ledger = _ledger_with(df)
        result = asyncio.run(
            detect_sentinels(ledger, DetectSentinelsParams(dataset="dataset")),
        )
        assert "thal" in result.message
        assert "?" in result.message

    def test_reports_only_does_not_mutate(self) -> None:
        df = pd.DataFrame({"chol": [0] * 5 + list(range(100, 115))})
        ledger = _ledger_with(df)

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        before = asyncio.run(_get()).copy()
        asyncio.run(
            detect_sentinels(ledger, DetectSentinelsParams(dataset="dataset")),
        )
        after = asyncio.run(_get())
        pd.testing.assert_frame_equal(before, after)

    def test_below_threshold_filtered_out(self) -> None:
        # One zero in 200 rows (0.5%), below the 1% default.
        df = pd.DataFrame({"x": [0, *list(range(1, 200))]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            detect_sentinels(ledger, DetectSentinelsParams(dataset="dataset")),
        )
        assert "No candidates met the frequency threshold" in result.message

    def test_custom_candidates_override_defaults(self) -> None:
        df = pd.DataFrame({"x": [77] * 10 + list(range(50, 60))})
        ledger = _ledger_with(df)
        result = asyncio.run(
            detect_sentinels(
                ledger,
                DetectSentinelsParams(dataset="dataset", candidates=[77]),
            ),
        )
        assert "77" in result.message

    def test_binary_zero_is_valid_category(self) -> None:
        # marital_status-style 0/1 column: 0 is a valid level, not a sentinel.
        df = pd.DataFrame({"marital_status": [0] * 40 + [1] * 60})
        ledger = _ledger_with(df)
        result = asyncio.run(
            detect_sentinels(ledger, DetectSentinelsParams(dataset="dataset")),
        )
        assert "marital_status" not in result.message
        assert "No candidates met the frequency threshold" in result.message

    def test_ordinal_zero_is_valid_category(self) -> None:
        # Ordinal 0..4 column: 0 is a valid level even though it meets frequency.
        df = pd.DataFrame({"severity": [0] * 30 + [1] * 20 + [2] * 20 + [3] * 20 + [4] * 10})
        ledger = _ledger_with(df)
        result = asyncio.run(
            detect_sentinels(ledger, DetectSentinelsParams(dataset="dataset")),
        )
        assert "severity" not in result.message

    def test_out_of_range_sentinel_in_categorical_column(self) -> None:
        # Category codes 0..3 with -9 as a sentinel: 0 stays valid, -9 is flagged.
        df = pd.DataFrame(
            {
                "disease": [0] * 30 + [1] * 20 + [2] * 20 + [3] * 20 + [-9] * 10,
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            detect_sentinels(ledger, DetectSentinelsParams(dataset="dataset")),
        )
        assert "disease" in result.message
        assert "-9" in result.message
        # The '0' level should not appear as a flagged value (only -9 should).
        disease_section = result.message.split("disease:", 1)[1].split("\n\n", 1)[0]
        assert "'0.0':" not in disease_section
        assert "'0':" not in disease_section


# ---------------------------------------------------------------------------
# binarize_target
# ---------------------------------------------------------------------------


class TestBinarizeTarget:
    def test_gt_zero_rule(self) -> None:
        df = pd.DataFrame({"num": [0, 1, 2, 3, 4, 0, 0], "feat": range(7)})
        ledger = _ledger_with(df)
        result = asyncio.run(
            binarize_target(
                ledger,
                BinarizeTargetParams(dataset="dataset", column="num", rule="gt_zero"),
            ),
        )
        assert "Error:" not in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        assert list(out["num"]) == [0, 1, 1, 1, 1, 0, 0]
        assert list(out["num_orig"]) == [0, 1, 2, 3, 4, 0, 0]

    def test_custom_rule(self) -> None:
        df = pd.DataFrame({"severity": ["mild", "severe", "none", "severe"]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            binarize_target(
                ledger,
                BinarizeTargetParams(
                    dataset="dataset",
                    column="severity",
                    rule="custom",
                    mapping={"none": 0, "mild": 0, "severe": 1},
                ),
            ),
        )
        assert "Error:" not in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        assert list(out["severity"]) == [0, 1, 0, 1]
        assert list(out["severity_orig"]) == ["mild", "severe", "none", "severe"]

    def test_custom_rule_missing_value_errors(self) -> None:
        df = pd.DataFrame({"severity": ["mild", "severe", "unknown"]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            binarize_target(
                ledger,
                BinarizeTargetParams(
                    dataset="dataset",
                    column="severity",
                    rule="custom",
                    mapping={"mild": 0, "severe": 1},
                ),
            ),
        )
        assert "Error:" in result.message
        assert "unknown" in result.message


# ---------------------------------------------------------------------------
# Stale-model gate
# ---------------------------------------------------------------------------


class TestStaleModelGate:
    def test_mark_noop_when_no_best_model(self) -> None:
        ledger = StateLedger()

        async def _flow() -> None:
            await mark_best_model_stale(ledger, "reason")
            # Nothing to invalidate, no flag stored.
            assert await get_best_model_stale_reason(ledger) is None

        asyncio.run(_flow())

    def test_fe_mutation_marks_stale(self) -> None:
        df = pd.DataFrame(
            {
                "a": range(20),
                "b": range(20, 40),
                "target": [0, 1] * 10,
            }
        )
        ledger = _ledger_with(df)

        async def _seed() -> None:
            await ledger.put("best_model", object())

        asyncio.run(_seed())

        asyncio.run(
            create_interaction_term(
                ledger,
                CreateInteractionTermParams(
                    dataset="dataset",
                    col_a="a",
                    col_b="b",
                    operation="multiply",
                ),
            )
        )

        async def _check() -> str | None:
            return await get_best_model_stale_reason(ledger)

        reason = asyncio.run(_check())
        assert reason is not None
        assert "create_interaction_term" in reason

    def test_reject_if_stale_returns_message(self) -> None:
        ledger = StateLedger()

        async def _seed() -> None:
            await ledger.put("best_model", object())
            await mark_best_model_stale(ledger, "drop_columns removed x")

        asyncio.run(_seed())

        async def _check() -> str | None:
            return await reject_if_best_model_stale(
                ledger,
                "best_model",
                "calc_metrics",
            )

        msg = asyncio.run(_check())
        assert msg is not None
        assert "calc_metrics refused" in msg
        assert "drop_columns removed x" in msg

    def test_reject_ignores_non_best_model_refs(self) -> None:
        ledger = StateLedger()

        async def _seed() -> None:
            await ledger.put("best_model", object())
            await mark_best_model_stale(ledger, "something")

        asyncio.run(_seed())

        async def _check() -> str | None:
            return await reject_if_best_model_stale(
                ledger,
                "model_xgboost",
                "calc_metrics",
            )

        assert asyncio.run(_check()) is None

    def test_clear_flag(self) -> None:
        ledger = StateLedger()

        async def _flow() -> str | None:
            await ledger.put("best_model", object())
            await mark_best_model_stale(ledger, "r")
            assert await get_best_model_stale_reason(ledger) == "r"
            await clear_best_model_stale_flag(ledger)
            return await get_best_model_stale_reason(ledger)

        assert asyncio.run(_flow()) == ""

    def test_drop_columns_marks_stale(self) -> None:
        df = pd.DataFrame({"a": range(10), "b": range(10), "target": [0, 1] * 5})
        ledger = _ledger_with(df)

        async def _seed() -> None:
            await ledger.put("best_model", object())

        asyncio.run(_seed())

        asyncio.run(
            drop_columns(
                ledger,
                DropColsParams(dataset="dataset", columns=["b"]),
            )
        )

        async def _check() -> str | None:
            return await get_best_model_stale_reason(ledger)

        reason = asyncio.run(_check())
        assert reason is not None
        assert "drop_columns" in reason


# ---------------------------------------------------------------------------
# CV-on-resampled refusal
# ---------------------------------------------------------------------------


class TestCvOnResampledGuard:
    def _with_resample_config(self) -> StateLedger:
        ledger = StateLedger()

        async def _setup() -> None:
            await ledger.put(
                "_config_resampled",
                {
                    "method": "smote",
                    "target_col": "y",
                    "source_dataset": "dataset",
                    "pre_counts": {0: 400, 1: 20},
                    "post_counts": {0: 400, 1: 400},
                    "train_rows_before": 420,
                    "train_rows_after": 800,
                },
            )

        asyncio.run(_setup())
        return ledger

    def test_rejects_train_data_reference(self) -> None:
        ledger = self._with_resample_config()

        async def _check() -> str | None:
            return await reject_if_cv_on_resampled(ledger, "train_data", "optuna_search")

        msg = asyncio.run(_check())
        assert msg is not None
        assert "optuna_search refused" in msg
        assert "synthetic" in msg

    def test_passes_unrelated_dataset(self) -> None:
        ledger = self._with_resample_config()

        async def _check() -> str | None:
            return await reject_if_cv_on_resampled(
                ledger,
                "dataset",
                "optuna_search",
            )

        assert asyncio.run(_check()) is None

    def test_no_config_means_no_refusal(self) -> None:
        ledger = StateLedger()

        async def _check() -> str | None:
            return await reject_if_cv_on_resampled(
                ledger,
                "train_data",
                "optuna_search",
            )

        assert asyncio.run(_check()) is None


# ---------------------------------------------------------------------------
# resample writes _config_resampled
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# impute_nulls.treat_values_as_null
# ---------------------------------------------------------------------------


class TestImputeWithTreatValuesAsNull:
    def test_coerces_numeric_sentinels_before_median(self) -> None:
        df = pd.DataFrame(
            {
                "chol": [0, 0, 0, 100, 150, 200, 250, 300, 0, 180],
                "age": [40, 45, 50, 55, 60, 65, 50, 55, 60, 65],
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            impute_nulls(
                ledger,
                ImputeNullsParams(
                    dataset="dataset",
                    strategy="median",
                    columns=["chol"],
                    treat_values_as_null=[0],
                ),
            )
        )
        assert "Error:" not in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        # Median of non-sentinel values [100, 150, 200, 250, 300, 180] = 190
        assert (out["chol"] != 0).all()
        assert out["chol"].median() == 190.0

    def test_no_sentinel_list_preserves_existing_behavior(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, float("nan"), 4.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            impute_nulls(
                ledger,
                ImputeNullsParams(dataset="dataset", strategy="median"),
            )
        )
        assert "Error:" not in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        # NaN imputed with median of [1, 2, 4] = 2
        assert out["x"].isna().sum() == 0

    def test_message_reports_coerced_count(self) -> None:
        df = pd.DataFrame({"x": [0, 0, 5, 10, 15]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            impute_nulls(
                ledger,
                ImputeNullsParams(
                    dataset="dataset",
                    strategy="median",
                    columns=["x"],
                    treat_values_as_null=[0],
                ),
            )
        )
        assert "Coerced 2 value(s) to NaN" in result.message


# ---------------------------------------------------------------------------
# replace_values
# ---------------------------------------------------------------------------


class TestReplaceValues:
    def test_default_replaces_with_nan(self) -> None:
        df = pd.DataFrame({"chol": [0, 100, 0, 200], "age": [40, 50, 60, 55]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            replace_values(
                ledger,
                ReplaceValuesParams(dataset="dataset", column="chol", values=[0]),
            )
        )
        assert "Error:" not in result.message
        assert "2 occurrence(s)" in result.message
        assert "NaN" in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        assert out["chol"].isna().sum() == 2

    def test_explicit_to_remaps_labels(self) -> None:
        df = pd.DataFrame({"status": ["?", "active", "?", "inactive"]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            replace_values(
                ledger,
                ReplaceValuesParams(
                    dataset="dataset",
                    column="status",
                    values=["?"],
                    to="unknown",
                ),
            )
        )
        assert "Error:" not in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        assert list(out["status"]) == ["unknown", "active", "unknown", "inactive"]

    def test_missing_column_errors(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            replace_values(
                ledger,
                ReplaceValuesParams(dataset="dataset", column="nope", values=[1]),
            )
        )
        assert "Error:" in result.message
        assert "not found" in result.message

    def test_replace_values_marks_best_model_stale(self) -> None:
        df = pd.DataFrame({"x": [0, 1, 2, 3]})
        ledger = _ledger_with(df)

        async def _seed() -> None:
            await ledger.put("best_model", object())

        asyncio.run(_seed())

        asyncio.run(
            replace_values(
                ledger,
                ReplaceValuesParams(dataset="dataset", column="x", values=[0]),
            )
        )

        from governor_ds_tools.tools._helpers import (
            get_best_model_stale_reason,
        )

        async def _check() -> str | None:
            return await get_best_model_stale_reason(ledger)

        reason = asyncio.run(_check())
        assert reason is not None
        assert "replace_values" in reason


# ---------------------------------------------------------------------------
# impute_knn
# ---------------------------------------------------------------------------


class TestImputeKnn:
    def test_fills_nan_with_neighborhood_value(self) -> None:
        # Two tight clusters in feature space; the NaN lies in the
        # 'high' cluster so KNN should return a value close to that
        # cluster's mean, not the global median.
        df = pd.DataFrame(
            {
                "x": [1.0, 1.0, 1.0, 10.0, 10.0, 10.0],
                "y": [1.0, 1.0, 1.0, 10.0, 10.0, 10.0],
                "z": [0.1, 0.2, 0.15, float("nan"), 9.5, 10.5],
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            impute_knn(
                ledger,
                ImputeKnnParams(
                    dataset="dataset",
                    columns=["z"],
                    n_neighbors=2,
                ),
            )
        )
        assert "Error:" not in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        assert not out["z"].isna().any()
        # The imputed value at index 3 should be drawn from the 'high'
        # cluster (around 10), nowhere near the global mean of 'z'.
        assert out.loc[3, "z"] > 5.0

    def test_treat_values_as_null_coerces_first(self) -> None:
        df = pd.DataFrame(
            {
                "x": [1.0, 1.0, 2.0, 2.0, 10.0, 10.0],
                "y": [100.0, 100.0, 200.0, 200.0, 0.0, 50.0],
            }
        )
        ledger = _ledger_with(df)
        # 0.0 in 'y' is the sentinel, should be imputed, not kept.
        asyncio.run(
            impute_knn(
                ledger,
                ImputeKnnParams(
                    dataset="dataset",
                    columns=["y"],
                    n_neighbors=1,
                    treat_values_as_null=[0.0],
                ),
            )
        )

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        # The sentinel at index 4 (x=10.0) should be imputed from the
        # nearest neighbor, which in 'x' space is index 5 (also x=10.0).
        assert out.loc[4, "y"] == 50.0

    def test_non_numeric_column_errors(self) -> None:
        df = pd.DataFrame(
            {
                "a": ["x", "y", "z"],
                "b": [1, 2, 3],
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            impute_knn(
                ledger,
                ImputeKnnParams(dataset="dataset", columns=["a"]),
            )
        )
        assert "Error:" in result.message
        assert "non-numeric" in result.message

    def test_marks_best_model_stale(self) -> None:
        df = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0, 4.0, 5.0],
                "y": [10.0, float("nan"), 30.0, 40.0, 50.0],
            }
        )
        ledger = _ledger_with(df)

        async def _seed() -> None:
            await ledger.put("best_model", object())

        asyncio.run(_seed())

        asyncio.run(
            impute_knn(
                ledger,
                ImputeKnnParams(dataset="dataset", columns=["y"], n_neighbors=2),
            )
        )

        from governor_ds_tools.tools._helpers import (
            get_best_model_stale_reason,
        )

        async def _check() -> str | None:
            return await get_best_model_stale_reason(ledger)

        reason = asyncio.run(_check())
        assert reason is not None
        assert "impute_knn" in reason


# ---------------------------------------------------------------------------
# add_missing_indicator
# ---------------------------------------------------------------------------


class TestAddMissingIndicator:
    def test_basic_nan_mask(self) -> None:
        df = pd.DataFrame({"ca": [0, 1, float("nan"), 2, float("nan")]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_missing_indicator(
                ledger,
                AddMissingIndicatorParams(dataset="dataset", columns=["ca"]),
            )
        )
        assert "Error:" not in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        assert "ca_missing" in out.columns
        assert list(out["ca_missing"]) == [0, 0, 1, 0, 1]

    def test_values_as_null_counts_sentinels(self) -> None:
        df = pd.DataFrame({"chol": [0, 100, 0, 200, 150]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_missing_indicator(
                ledger,
                AddMissingIndicatorParams(
                    dataset="dataset",
                    columns=["chol"],
                    values_as_null=[0],
                ),
            )
        )
        assert "Error:" not in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        assert list(out["chol_missing"]) == [1, 0, 1, 0, 0]
        # Source column is unchanged, caller is expected to impute
        # separately.
        assert list(out["chol"]) == [0, 100, 0, 200, 150]

    def test_missing_column_errors(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_missing_indicator(
                ledger,
                AddMissingIndicatorParams(dataset="dataset", columns=["nope"]),
            )
        )
        assert "Error:" in result.message
        assert "not found" in result.message

    def test_marks_best_model_stale(self) -> None:
        df = pd.DataFrame({"x": [1, 2, float("nan")]})
        ledger = _ledger_with(df)

        async def _seed() -> None:
            await ledger.put("best_model", object())

        asyncio.run(_seed())

        asyncio.run(
            add_missing_indicator(
                ledger,
                AddMissingIndicatorParams(dataset="dataset", columns=["x"]),
            )
        )

        from governor_ds_tools.tools._helpers import (
            get_best_model_stale_reason,
        )

        async def _check() -> str | None:
            return await get_best_model_stale_reason(ledger)

        reason = asyncio.run(_check())
        assert reason is not None
        assert "add_missing_indicator" in reason


# ---------------------------------------------------------------------------
# add_binned_feature
# ---------------------------------------------------------------------------


class TestAddBinnedFeature:
    def test_quantile_strategy_default_name(self) -> None:
        df = pd.DataFrame({"age": list(range(20, 80))})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_binned_feature(
                ledger,
                AddBinnedFeatureParams(dataset="dataset", column="age", n_bins=4),
            )
        )
        assert "Error:" not in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        assert "age_binned" in out.columns
        # Four buckets, roughly equal-frequency.
        counts = out["age_binned"].value_counts().to_dict()
        assert len(counts) == 4
        assert all(12 <= n <= 18 for n in counts.values())

    def test_custom_strategy_with_edges(self) -> None:
        df = pd.DataFrame({"age": [30, 40, 50, 55, 60, 70, 80]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_binned_feature(
                ledger,
                AddBinnedFeatureParams(
                    dataset="dataset",
                    column="age",
                    strategy="custom",
                    bin_edges=[45, 55, 65],
                    output_name="age_bucket",
                ),
            )
        )
        assert "Error:" not in result.message

        async def _get() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_get())
        assert "age_bucket" in out.columns
        # Four buckets: <45, 45-55, 55-65, 65+ → codes 0..3.
        # 30,40 → 0; 50 → 1; 55 is on the boundary of bucket 1-2 (right-
        # closed by default); 60 → 2; 70,80 → 3.
        assert list(out["age_bucket"]) == [0, 0, 1, 1, 2, 3, 3]

    def test_custom_strategy_requires_edges(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_binned_feature(
                ledger,
                AddBinnedFeatureParams(dataset="dataset", column="x", strategy="custom"),
            )
        )
        assert "Error:" in result.message
        assert "bin_edges" in result.message

    def test_non_numeric_column_errors(self) -> None:
        df = pd.DataFrame({"label": ["a", "b", "c"]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_binned_feature(
                ledger,
                AddBinnedFeatureParams(dataset="dataset", column="label"),
            )
        )
        assert "Error:" in result.message
        assert "numeric" in result.message

    def test_marks_best_model_stale(self) -> None:
        df = pd.DataFrame({"x": list(range(50))})
        ledger = _ledger_with(df)

        async def _seed() -> None:
            await ledger.put("best_model", object())

        asyncio.run(_seed())
        asyncio.run(
            add_binned_feature(
                ledger,
                AddBinnedFeatureParams(dataset="dataset", column="x", n_bins=3),
            )
        )

        from governor_ds_tools.tools._helpers import (
            get_best_model_stale_reason,
        )

        async def _check() -> str | None:
            return await get_best_model_stale_reason(ledger)

        reason = asyncio.run(_check())
        assert reason is not None
        assert "add_binned_feature" in reason


def test_resample_writes_config_marker() -> None:
    df = _imbalanced(n=600)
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

    async def _get_config() -> dict[str, Any]:
        return await ledger.get("_config_resampled")

    config = asyncio.run(_get_config())
    assert config["method"] == "random_oversample"
    assert config["source_dataset"] == "dataset"
    assert config["train_rows_after"] >= config["train_rows_before"]
