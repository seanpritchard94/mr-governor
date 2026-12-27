"""Tests for the tool-ergonomics fixes that came out of the
2026-04-20-21-18-40 CLTV run:

1. sklearn-scorer aliasing (``rmse`` → ``neg_root_mean_squared_error``)
   in ``grid_search`` / ``optuna_search``, so regression workflows with
   ``_config_target_metric='rmse'`` don't crash with InvalidParameterError.
2. ``create_interaction_term(operation='divide')`` auto-handles
   divide-by-zero rather than leaving NaN for a follow-up
   ``impute_nulls`` call.
3. ``replace_values`` accepts a ``mapping=`` dict for multi-target
   remapping in a single call (ordinal encoding where label_encode's
   alphabetical order doesn't match the domain).
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.tools._helpers import (
    resolve_sklearn_scorer,
    unflip_sklearn_score,
)
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_setup())
    return ledger


class TestResolveSklearnScorer:
    def test_rmse_mapped_to_neg_scorer(self) -> None:
        assert resolve_sklearn_scorer("rmse") == "neg_root_mean_squared_error"

    def test_mae_mapped_to_neg_scorer(self) -> None:
        assert resolve_sklearn_scorer("mae") == "neg_mean_absolute_error"

    def test_mape_mapped(self) -> None:
        assert resolve_sklearn_scorer("mape") == "neg_mean_absolute_percentage_error"

    def test_auc_mapped_to_roc_auc(self) -> None:
        assert resolve_sklearn_scorer("auc") == "roc_auc"

    def test_logloss_mapped_to_neg_scorer(self) -> None:
        assert resolve_sklearn_scorer("logloss") == "neg_log_loss"

    def test_canonical_name_passes_through(self) -> None:
        assert resolve_sklearn_scorer("balanced_accuracy") == "balanced_accuracy"
        assert resolve_sklearn_scorer("r2") == "r2"
        assert resolve_sklearn_scorer("f1_weighted") == "f1_weighted"

    def test_case_insensitive(self) -> None:
        assert resolve_sklearn_scorer("RMSE") == "neg_root_mean_squared_error"

    def test_none_passes_through(self) -> None:
        assert resolve_sklearn_scorer(None) is None

    def test_unknown_passes_through(self) -> None:
        # An unrecognized name is returned as-is; sklearn will raise its
        # own error downstream if it truly isn't a valid scorer. This is
        # better than masking the error with a silent rename.
        assert resolve_sklearn_scorer("made_up_scorer") == "made_up_scorer"


class TestUnflipSklearnScore:
    def test_neg_scorer_is_flipped(self) -> None:
        # sklearn returns -rmse via neg_root_mean_squared_error; the
        # natural metric value is the positive.
        assert unflip_sklearn_score("neg_root_mean_squared_error", -0.53) == 0.53

    def test_non_neg_scorer_passes_through(self) -> None:
        assert unflip_sklearn_score("r2", 0.33) == 0.33
        assert unflip_sklearn_score("balanced_accuracy", 0.86) == 0.86


class TestCreateInteractionTermDivide:
    def test_divide_by_zero_filled_with_zero(self) -> None:
        from governor_ds_tools.schemas import CreateInteractionTermParams
        from governor_ds_tools.tools.feature_eng import (
            create_interaction_term,
        )

        # Row 2 has col_b=0, that's the divide-by-zero case.
        df = pd.DataFrame({"a": [10, 20, 30, 40], "b": [2, 4, 0, 5]})
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await create_interaction_term(
                ledger,
                CreateInteractionTermParams(
                    dataset="dataset",
                    col_a="a",
                    col_b="b",
                    operation="divide",
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        new_col = out["a_divide_b"]
        # No NaN leaks through.
        assert not new_col.isna().any()
        # Row 2's divide-by-zero result becomes 0, not NaN.
        assert new_col.iloc[2] == 0
        # Clean rows compute normally.
        assert new_col.iloc[0] == 5.0
        assert new_col.iloc[1] == 5.0

    def test_inf_also_filled_with_zero(self) -> None:
        from governor_ds_tools.schemas import CreateInteractionTermParams
        from governor_ds_tools.tools.feature_eng import (
            create_interaction_term,
        )

        # Very small float that causes inf after division
        df = pd.DataFrame(
            {
                "a": [1e300, 1.0],
                "b": [1e-300, 2.0],
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await create_interaction_term(
                ledger,
                CreateInteractionTermParams(
                    dataset="dataset",
                    col_a="a",
                    col_b="b",
                    operation="divide",
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        new_col = out["a_divide_b"]
        assert not new_col.isna().any()
        assert not np.isinf(new_col).any()

    def test_multiply_untouched_by_zero_filling(self) -> None:
        # Multiply never produces NaN/inf from a 0, so the fill path
        # shouldn't engage, verifies we didn't over-generalize.
        from governor_ds_tools.schemas import CreateInteractionTermParams
        from governor_ds_tools.tools.feature_eng import (
            create_interaction_term,
        )

        df = pd.DataFrame({"a": [1, 2, 3], "b": [0, 4, 0]})
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await create_interaction_term(
                ledger,
                CreateInteractionTermParams(
                    dataset="dataset",
                    col_a="a",
                    col_b="b",
                    operation="multiply",
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        # Multiplication by 0 is a real 0, not a divide-by-zero fill.
        assert list(out["a_multiply_b"]) == [0, 8, 0]


class TestReplaceValuesMapping:
    def test_mapping_shape_remaps_in_one_call(self) -> None:
        from governor_ds_tools.schemas import ReplaceValuesParams
        from governor_ds_tools.tools.cleaning import replace_values

        # income column with the ordering that bit the 2026-04-20 runs.
        df = pd.DataFrame(
            {
                "income": ["<=2L", "2L-5L", "5L-10L", "More than 10L", "2L-5L"],
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await replace_values(
                ledger,
                ReplaceValuesParams(
                    dataset="dataset",
                    column="income",
                    mapping={
                        "<=2L": 0,
                        "2L-5L": 1,
                        "5L-10L": 2,
                        "More than 10L": 3,
                    },
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        assert list(out["income"]) == [0, 1, 2, 3, 1]

    def test_mapping_preserves_unmapped_values(self) -> None:
        # Values not in the mapping must stay untouched (common when
        # the caller is only remapping a subset).
        from governor_ds_tools.schemas import ReplaceValuesParams
        from governor_ds_tools.tools.cleaning import replace_values

        df = pd.DataFrame({"col": ["a", "b", "c", "d"]})
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await replace_values(
                ledger,
                ReplaceValuesParams(
                    dataset="dataset",
                    column="col",
                    mapping={"a": "X", "c": "Y"},
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        assert list(out["col"]) == ["X", "b", "Y", "d"]

    def test_values_and_mapping_mutually_exclusive(self) -> None:
        from governor_ds_tools.schemas import ReplaceValuesParams
        from governor_ds_tools.tools.cleaning import replace_values

        df = pd.DataFrame({"col": ["a", "b"]})
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await replace_values(
                ledger,
                ReplaceValuesParams(
                    dataset="dataset",
                    column="col",
                    values=["a"],
                    to="X",
                    mapping={"b": "Y"},
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert msg.startswith("Error")
        assert "mapping" in msg
        assert "values" in msg

    def test_neither_provided_errors(self) -> None:
        from governor_ds_tools.schemas import ReplaceValuesParams
        from governor_ds_tools.tools.cleaning import replace_values

        df = pd.DataFrame({"col": ["a", "b"]})
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await replace_values(
                ledger,
                ReplaceValuesParams(dataset="dataset", column="col"),
            )
            return result.message

        msg = asyncio.run(_go())
        assert msg.startswith("Error")

    def test_values_shape_still_works(self) -> None:
        # Regression check: the original call shape (values + to) must
        # still behave as before, sentinel cleanup is the most common
        # use and we can't break it.
        from governor_ds_tools.schemas import ReplaceValuesParams
        from governor_ds_tools.tools.cleaning import replace_values

        df = pd.DataFrame({"col": [0, 1, 0, 2, 0]})
        ledger = _ledger_with(df)

        async def _go() -> pd.Series:
            await replace_values(
                ledger,
                ReplaceValuesParams(
                    dataset="dataset",
                    column="col",
                    values=[0],
                ),
            )
            out = await ledger.get("dataset")
            return out["col"]

        col = asyncio.run(_go())
        # 0s → NaN, other values preserved.
        assert col.isna().sum() == 3
        assert col.dropna().tolist() == [1.0, 2.0]


class TestGridSearchWithRmse:
    """End-to-end: grid_search with rmse-configured workflow must not
    crash, must report the natural rmse value (not the sklearn neg_
    form), and must track best-model on rmse."""

    def test_grid_search_rmse_regression(self) -> None:
        pytest.importorskip("xgboost")
        import asyncio

        import pandas as pd

        from governor_ds_tools.schemas import GridSearchParams
        from governor_ds_tools.tools.classification import grid_search
        from governor_mcp_kit.ledger import StateLedger

        rng = np.random.default_rng(0)
        n = 300
        df = pd.DataFrame(
            {
                "x0": rng.normal(0, 1, n),
                "x1": rng.normal(0, 1, n),
                "cltv": rng.uniform(10, 100, n),
            }
        )

        ledger = StateLedger()

        async def _go() -> tuple[str, dict[str, float] | None]:
            await ledger.put("dataset", df)
            await ledger.put("_config_target_metric", "rmse")
            await ledger.put("_config_report_metrics", ["rmse", "r2", "mae"])

            result = await grid_search(
                ledger,
                GridSearchParams(
                    dataset="dataset",
                    target_col="cltv",
                    model_type="xgboost",
                    param_grid={"n_estimators": [10], "max_depth": [3]},
                ),
            )
            return result.message, result.metrics

        msg, metrics = asyncio.run(_go())
        # The old failure mode: "InvalidParameterError: The 'scoring'
        # parameter ... must be a str among ...". Must not appear.
        assert "InvalidParameterError" not in msg
        assert "Error:" not in msg
        # The reported rmse must be positive (not the negative sklearn
        # form), and must be a plausible rmse value.
        assert "rmse" in metrics
        assert metrics["rmse"] > 0


# ---------------------------------------------------------------------------
# one_hot_encode column-name sanitization. LightGBM and XGBoost internally
# rewrite feature names that contain spaces or special chars (LightGBM
# raises outright; XGBoost quietly renames). Sanitizing at encode time
# prevents calc_metrics' schema-drift guard from firing on a false
# mismatch, as observed in the 2026-04-21 CLTV run with
# qualification_High School → qualification_High_School.
# ---------------------------------------------------------------------------


class TestOneHotEncodeSanitizesColumnNames:
    def test_spaces_in_category_become_underscores(self) -> None:
        from governor_ds_tools.schemas import OneHotEncodeParams
        from governor_ds_tools.tools.feature_eng import (
            one_hot_encode,
        )

        df = pd.DataFrame(
            {
                "qualification": [
                    "High School",
                    "Bachelors",
                    "Others",
                    "High School",
                    "Bachelors",
                ]
                * 4,
                "target": list(range(20)),
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> tuple[str, pd.DataFrame]:
            result = await one_hot_encode(
                ledger,
                OneHotEncodeParams(
                    dataset="dataset",
                    columns=["qualification"],
                ),
            )
            out = await ledger.get("dataset")
            return result.message, out

        msg, out = asyncio.run(_go())
        assert "Error" not in msg
        new_cols = [c for c in out.columns if c.startswith("qualification_")]
        # None of the new columns should contain whitespace or dots.
        assert all(" " not in c and "." not in c for c in new_cols), new_cols
        # The specific rename we care about from the CLTV run:
        assert "qualification_High_School" in new_cols
        # Message mentions sanitization so the specialist sees it happened.
        assert "Sanitized" in msg

    def test_already_clean_names_pass_through_unchanged(self) -> None:
        from governor_ds_tools.schemas import OneHotEncodeParams
        from governor_ds_tools.tools.feature_eng import (
            one_hot_encode,
        )

        df = pd.DataFrame(
            {
                "policy": ["A", "B", "C", "A", "B"] * 4,
                "target": list(range(20)),
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> tuple[str, pd.DataFrame]:
            result = await one_hot_encode(
                ledger,
                OneHotEncodeParams(
                    dataset="dataset",
                    columns=["policy"],
                ),
            )
            out = await ledger.get("dataset")
            return result.message, out

        msg, out = asyncio.run(_go())
        assert "Error" not in msg
        # No sanitization needed, so the message shouldn't advertise it.
        assert "Sanitized" not in msg
        assert "policy_B" in out.columns
        assert "policy_C" in out.columns


# ---------------------------------------------------------------------------
# create_interaction_term binary-input warning. Tree models learn binary
# splits natively, so binary × X interactions burn compute and get pruned
# as low-importance. The warning teaches the specialist mid-run rather
# than only catching it downstream in drop_low_importance_features.
# ---------------------------------------------------------------------------


class TestCreateInteractionTermBinaryWarning:
    def test_warns_when_col_a_is_binary(self) -> None:
        from governor_ds_tools.schemas import CreateInteractionTermParams
        from governor_ds_tools.tools.feature_eng import (
            create_interaction_term,
        )

        df = pd.DataFrame(
            {
                "is_married": [0, 1, 0, 1, 0, 1] * 4,
                "income": list(range(24)),
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await create_interaction_term(
                ledger,
                CreateInteractionTermParams(
                    dataset="dataset",
                    col_a="is_married",
                    col_b="income",
                    operation="multiply",
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        # Feature is still created, warning is advisory, not a reject.
        assert "Created interaction term" in msg
        assert "WARNING" in msg
        assert "is_married" in msg
        assert "≤2 unique" in msg

    def test_no_warning_when_both_sides_are_continuous(self) -> None:
        from governor_ds_tools.schemas import CreateInteractionTermParams
        from governor_ds_tools.tools.feature_eng import (
            create_interaction_term,
        )

        df = pd.DataFrame(
            {
                "income": list(range(20)),
                "vintage": [x * 2 for x in range(20)],
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await create_interaction_term(
                ledger,
                CreateInteractionTermParams(
                    dataset="dataset",
                    col_a="income",
                    col_b="vintage",
                    operation="multiply",
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "WARNING" not in msg


# ---------------------------------------------------------------------------
# target_encode low-cardinality reject. Target-encoding a binary adds no
# signal to trees (scale-invariant) and leaks the target without
# meaningful smoothing. Tuning in the 2026-04-21 CLTV run instructed FE
# to target_encode num_policies (binary) as the "fix" for a plateau.
# ---------------------------------------------------------------------------


class TestTargetEncodeRejectsBinary:
    def test_rejects_when_all_columns_are_binary(self) -> None:
        from governor_ds_tools.schemas import TargetEncodeParams
        from governor_ds_tools.tools.feature_eng import target_encode

        df = pd.DataFrame(
            {
                "num_policies": [0, 1, 0, 1, 0, 1] * 8,
                "cltv": list(range(48)),
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await target_encode(
                ledger,
                TargetEncodeParams(
                    dataset="dataset",
                    columns=["num_policies"],
                    target_col="cltv",
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "Error" in msg
        assert "num_policies" in msg
        assert "≤2 unique" in msg
        # Should point the caller at an actionable remedy.
        assert "add_binned_feature" in msg or "higher-cardinality" in msg

    def test_rejects_batch_if_any_column_is_binary(self) -> None:
        """When multiple columns are passed together, a single binary
        contaminant must surface before any encoding happens, otherwise
        the caller silently gets partial work and a half-encoded dataset."""
        from governor_ds_tools.schemas import TargetEncodeParams
        from governor_ds_tools.tools.feature_eng import target_encode

        df = pd.DataFrame(
            {
                "num_policies": [0, 1, 0, 1, 0, 1] * 8,
                "area": ["N", "S", "E", "W", "N", "S"] * 8,
                "cltv": list(range(48)),
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await target_encode(
                ledger,
                TargetEncodeParams(
                    dataset="dataset",
                    columns=["num_policies", "area"],
                    target_col="cltv",
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "Error" in msg
        assert "num_policies" in msg

        async def _read() -> pd.DataFrame:
            return await ledger.get("dataset")

        out = asyncio.run(_read())
        # Neither column was mutated on reject path, target_encode would
        # have rewritten 'area' to float means, so the string values
        # being intact proves nothing partial landed.
        assert set(out["area"].unique().tolist()) == {"N", "S", "E", "W"}

    def test_accepts_higher_cardinality_column(self) -> None:
        from governor_ds_tools.schemas import TargetEncodeParams
        from governor_ds_tools.tools.feature_eng import target_encode

        # sklearn's TargetEncoder does 5-fold CV internally, need a
        # float target so it picks the regression path (an integer target
        # is treated as classification with StratifiedKFold).
        df = pd.DataFrame(
            {
                "area": ["N", "S", "E", "W"] * 50,
                "cltv": np.linspace(1.0, 100.0, 200),
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await target_encode(
                ledger,
                TargetEncodeParams(
                    dataset="dataset",
                    columns=["area"],
                    target_col="cltv",
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "Error" not in msg
        assert "Target-encoded" in msg
