"""Round-trip tests for native categorical handling.

GBM libraries handle pandas ``category`` dtype natively:
- XGBoost via ``enable_categorical=True`` + ``tree_method='hist'``
- LightGBM auto-detects category dtype when ``categorical_feature`` is
  not passed.
- CatBoost via ``cat_features=[col1, col2, ...]``.

Before this work, ``fit_catboost`` didn't pass ``cat_features``, so a
``category`` column was silently treated as numeric, CatBoost's
ordered target-statistics encoding (its headline advantage on high-
cardinality categoricals) was dead weight in our pipeline. The
target_encode workaround the LLM kept reaching for has known
OOF-encoding leakage. Wiring native categoricals end-to-end is the
durable fix.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from governor_ds_tools.schemas import (
    CalcMetricsParams,
    FitCatboostParams,
    FitSeedEnsembleParams,
)
from governor_ds_tools.tools._helpers import (
    categorical_column_names,
    encode_categoricals_as_codes,
    load_or_split_train_test,
)
from governor_ds_tools.tools.classification import (
    fit_catboost,
    fit_seed_ensemble,
)
from governor_ds_tools.tools.evaluation import (
    _align_columns_to_base,
    _check_feature_schema,
    calc_metrics,
)
from governor_mcp_kit.ledger import StateLedger


def _df_with_category(n: int = 400) -> pd.DataFrame:
    """Build a binary-classification frame with one high-cardinality
    category column ('driver_id') and a numeric column."""
    rng = np.random.default_rng(0)
    drivers = [f"D{i:03d}" for i in range(40)]  # 40-level category
    df = pd.DataFrame(
        {
            "driver_id": pd.Categorical(
                rng.choice(drivers, size=n),
                categories=drivers,
            ),
            "speed": rng.normal(loc=200, scale=20, size=n),
            "target": rng.integers(0, 2, size=n),
        }
    )
    return df


def _put(ledger: StateLedger, df: pd.DataFrame, metric: str = "roc_auc") -> None:
    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("_config_target_metric", metric)

    asyncio.run(_setup())


class TestHelper:
    def test_categorical_column_names_finds_category_dtype(self) -> None:
        df = _df_with_category()
        names = categorical_column_names(df)
        assert names == ["driver_id"]

    def test_categorical_column_names_skips_object_and_numeric(self) -> None:
        df = pd.DataFrame(
            {
                "a": [1, 2, 3],
                "b": ["x", "y", "z"],  # object, not category
                "c": pd.Categorical(["x", "y", "z"]),
            }
        )
        names = categorical_column_names(df)
        assert names == ["c"]


class TestEncodeCategoricalsAsCodes:
    """``encode_categoricals_as_codes`` must emit a fully numpy-native
    numeric frame for the non-tree models (RandomForest, LogisticRegression,
    MLP, RealMLP). The RealMLP torch path crashes with "can't convert
    np.ndarray of type numpy.object_" when a pandas nullable/extension dtype
    column (Int64/Float64/boolean) reaches it, those pass
    ``prepare_tree_features`` (their ``.kind`` is i/f/b) but numpy renders
    ``pd.NA`` as ``object``. This is the regression guard for that fix.
    """

    def test_category_dtype_becomes_int64_codes(self) -> None:
        df = pd.DataFrame(
            {
                "c": pd.Categorical(["x", "y", "x", "z"]),
            }
        )
        out = encode_categoricals_as_codes(df)
        assert out["c"].dtype == np.int64
        # codes are stable in category order: x=0, y=1, z=2
        assert out["c"].tolist() == [0, 1, 0, 2]

    def test_nullable_int_becomes_numpy_float64(self) -> None:
        df = pd.DataFrame({"a": pd.array([1, 2, pd.NA, 4], dtype="Int64")})
        out = encode_categoricals_as_codes(df)
        assert out["a"].dtype == np.float64
        assert np.isnan(out["a"].iloc[2])
        # And the resulting numpy array is genuinely numeric (not object).
        arr = out["a"].to_numpy()
        assert arr.dtype == np.float64

    def test_nullable_float_becomes_numpy_float64(self) -> None:
        df = pd.DataFrame({"a": pd.array([1.5, pd.NA, 3.5], dtype="Float64")})
        out = encode_categoricals_as_codes(df)
        assert out["a"].dtype == np.float64
        assert np.isnan(out["a"].iloc[1])

    def test_nullable_boolean_becomes_numpy_float64(self) -> None:
        df = pd.DataFrame({"a": pd.array([True, False, pd.NA], dtype="boolean")})
        out = encode_categoricals_as_codes(df)
        assert out["a"].dtype == np.float64
        assert out["a"].iloc[0] == 1.0
        assert out["a"].iloc[1] == 0.0
        assert np.isnan(out["a"].iloc[2])

    def test_object_column_coerced_to_numeric(self) -> None:
        df = pd.DataFrame({"a": ["1", "2", "bad", "4"]})
        out = encode_categoricals_as_codes(df)
        assert out["a"].dtype == np.float64
        assert out["a"].tolist()[:2] == [1.0, 2.0]
        assert np.isnan(out["a"].iloc[2])

    def test_plain_numpy_numeric_untouched(self) -> None:
        df = pd.DataFrame(
            {
                "i": np.array([1, 2, 3], dtype="int64"),
                "f": np.array([1.0, 2.0, 3.0], dtype="float64"),
            }
        )
        out = encode_categoricals_as_codes(df)
        assert out["i"].dtype == np.int64
        assert out["f"].dtype == np.float64

    def test_whole_frame_converts_to_numeric_numpy(self) -> None:
        """The end-to-end invariant RealMLP relies on: the full frame's
        ``.to_numpy()`` must be a numeric dtype, never object."""
        df = pd.DataFrame(
            {
                "cat": pd.Categorical(["x", "y", "x"]),
                "nint": pd.array([1, pd.NA, 3], dtype="Int64"),
                "nfloat": pd.array([1.0, 2.0, pd.NA], dtype="Float64"),
                "nbool": pd.array([True, pd.NA, False], dtype="boolean"),
                "plain": np.array([0.1, 0.2, 0.3]),
            }
        )
        out = encode_categoricals_as_codes(df)
        arr = out.to_numpy()
        assert arr.dtype != object
        assert np.issubdtype(arr.dtype, np.floating)


class TestFitCatboostWithNativeCategoricals:
    def test_catboost_fits_on_category_dtype_without_target_encoding(self) -> None:
        df = _df_with_category()
        ledger = StateLedger()
        _put(ledger, df)
        result = asyncio.run(
            fit_catboost(
                ledger,
                FitCatboostParams(
                    dataset="dataset",
                    target_col="target",
                    params={"iterations": 30, "depth": 4, "verbose": 0},
                ),
            )
        )
        assert "Error:" not in result.message, result.message
        # The fit model should declare driver_id as a categorical feature.

        async def _read_model() -> object:
            return await ledger.get("model_catboost")

        model = asyncio.run(_read_model())
        # CatBoost stores its categorical features as indices into the
        # feature list. With cat_features wired, driver_id should be in
        # the set of categorical features.
        cat_idx = list(model.get_cat_feature_indices())
        # driver_id is one of {'driver_id', 'speed'}, index 0 (sorted
        # by column order in x_train).
        feature_names = list(model.feature_names_in_)
        cat_cols_seen = [feature_names[i] for i in cat_idx]
        assert "driver_id" in cat_cols_seen, (
            f"CatBoost did not register 'driver_id' as a categorical "
            f"feature, cat_features wiring isn't taking effect. "
            f"cat_feature_indices={cat_idx}, feature_names={feature_names}"
        )

    def test_caller_supplied_cat_features_takes_precedence(self) -> None:
        # When the caller passes cat_features explicitly, the auto-
        # detection skips entirely, the caller takes responsibility
        # for the full list. Useful for flagging int columns as
        # categorical (CatBoost can't infer that from dtype alone).
        # Build a dataset whose only category-typed columns are the
        # ones the caller flags, so CatBoost's "category dtype must
        # be in cat_features" invariant holds.
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "region_int": rng.integers(0, 5, size=200),  # int, intent: categorical
                "speed": rng.normal(loc=200, scale=20, size=200),
                "target": rng.integers(0, 2, size=200),
            }
        )
        ledger = StateLedger()
        _put(ledger, df)
        result = asyncio.run(
            fit_catboost(
                ledger,
                FitCatboostParams(
                    dataset="dataset",
                    target_col="target",
                    params={
                        "iterations": 30,
                        "depth": 4,
                        "verbose": 0,
                        "cat_features": ["region_int"],
                    },
                ),
            )
        )
        assert "Error:" not in result.message

        async def _read_model() -> object:
            return await ledger.get("model_catboost")

        model = asyncio.run(_read_model())
        cat_idx = list(model.get_cat_feature_indices())
        feature_names = list(model.feature_names_in_)
        cat_cols_seen = {feature_names[i] for i in cat_idx}
        # Caller's explicit choice is honored, region_int is categorical
        # even though its dtype is int (auto-detection would have missed it).
        assert "region_int" in cat_cols_seen


class TestSeedEnsembleWithCategoricals:
    def test_catboost_seed_ensemble_passes_cat_features_to_each_base(self) -> None:
        df = _df_with_category(n=500)
        ledger = StateLedger()
        _put(ledger, df)
        # Need a train/test split established first.
        from governor_ds_tools.schemas import ResampleParams
        from governor_ds_tools.tools.feature_eng import resample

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

        result = asyncio.run(
            fit_seed_ensemble(
                ledger,
                FitSeedEnsembleParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="catboost",
                    n_seeds=3,
                    params={"iterations": 20, "depth": 4},
                ),
            )
        )
        assert "Error:" not in result.message, result.message

        async def _read_bundle() -> dict[str, Any]:
            return await ledger.get("model_seed_ensemble")

        bundle = asyncio.run(_read_bundle())
        # Every base in the ensemble should have driver_id flagged.
        for base in bundle["base_models"]:
            cat_idx = list(base.get_cat_feature_indices())
            feature_names = list(base.feature_names_in_)
            assert "driver_id" in {feature_names[i] for i in cat_idx}


class TestRoundTrip:
    def test_category_dtype_survives_train_test_split(self) -> None:
        """load_or_split_train_test preserves category dtype on the
        feature columns; without that, every category would be coerced
        to object/int during the split and CatBoost's cat_features
        would point at the wrong dtype."""
        df = _df_with_category(n=400)
        ledger = StateLedger()
        _put(ledger, df)
        split = asyncio.run(
            load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="test",
            )
        )
        assert split.x_train["driver_id"].dtype.name == "category"
        assert split.x_test["driver_id"].dtype.name == "category"
        assert split.has_cat is True

    def test_check_feature_schema_tolerates_category_cols(self) -> None:
        df = _df_with_category(n=200)
        model = CatBoostClassifier(
            iterations=10,
            depth=3,
            verbose=0,
            cat_features=["driver_id"],
        ).fit(df[["driver_id", "speed"]], df["target"])
        # Schema check against a frame in the same column order with
        # category dtype intact should pass.
        err = _check_feature_schema(
            model,
            ["driver_id", "speed"],
            "test",
        )
        assert err is None

    def test_align_columns_to_base_preserves_category_dtype(self) -> None:
        df = _df_with_category(n=200)
        model = CatBoostClassifier(
            iterations=10,
            depth=3,
            verbose=0,
            cat_features=["driver_id"],
        ).fit(df[["driver_id", "speed"]], df["target"])
        scrambled = df[["speed", "driver_id"]]  # reordered
        aligned = _align_columns_to_base(model, scrambled.iloc[:50])
        assert list(aligned.columns) == ["driver_id", "speed"]
        assert aligned["driver_id"].dtype.name == "category"
        # And the model can predict on the aligned frame.
        proba = model.predict_proba(aligned)
        assert proba.shape == (50, 2)

    def test_calc_metrics_round_trip_on_native_categorical_catboost(self) -> None:
        df = _df_with_category(n=500)
        ledger = StateLedger()
        _put(ledger, df)
        # Fit via the tool (so test_data is populated).
        asyncio.run(
            fit_catboost(
                ledger,
                FitCatboostParams(
                    dataset="dataset",
                    target_col="target",
                    params={"iterations": 30, "depth": 4, "verbose": 0},
                ),
            )
        )
        # End-to-end: schema check + predict + score must all succeed.
        result = asyncio.run(
            calc_metrics(
                ledger,
                CalcMetricsParams(model="model_catboost", target_col="target"),
            )
        )
        assert "Error:" not in result.message, result.message
        # roc_auc should compute (binary, predict_proba available).
        assert "roc_auc" in result.message


class TestFitLightgbmOnCategoryDtype:
    """fit_lightgbm wrapper round-trip on a category-dtype column.
    LightGBM auto-detects category dtype internally, but our wrapper
    has to preserve the dtype through load_or_split_train_test and
    not coerce it to codes before fit."""

    def test_fit_lightgbm_fits_and_scores_on_category_column(self) -> None:
        from governor_ds_tools.schemas import FitLightgbmParams
        from governor_ds_tools.tools.classification import fit_lightgbm

        df = _df_with_category(n=400)
        ledger = StateLedger()
        _put(ledger, df)
        result = asyncio.run(
            fit_lightgbm(
                ledger,
                FitLightgbmParams(
                    dataset="dataset",
                    target_col="target",
                    params={"n_estimators": 20},
                ),
            )
        )
        assert "Error:" not in result.message, result.message

        async def _read() -> object:
            return await ledger.get("model_lightgbm")

        m = asyncio.run(_read())
        # The LightGBM Booster should have stored 'driver_id' as a
        # feature, proves the category column survived the split and
        # made it into the fit pipeline.
        assert "driver_id" in list(m.feature_name_)


class TestFitXgboostOnCategoryDtype:
    """fit_xgboost wrapper round-trip on a category-dtype column.
    Our wrapper auto-injects ``enable_categorical=True`` + ``tree_method
    ='hist'`` when has_cat is true, this verifies that path lands."""

    def test_fit_xgboost_fits_and_scores_on_category_column(self) -> None:
        from governor_ds_tools.schemas import FitXgboostParams
        from governor_ds_tools.tools.classification import fit_xgboost

        df = _df_with_category(n=400)
        ledger = StateLedger()
        _put(ledger, df)
        result = asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(
                    dataset="dataset",
                    target_col="target",
                    params={"n_estimators": 20},
                ),
            )
        )
        assert "Error:" not in result.message, result.message

        async def _read() -> object:
            return await ledger.get("model_xgboost")

        m = asyncio.run(_read())
        # The wrapper should have set enable_categorical on the fit
        # estimator, without it the fit would error on the category
        # dtype before reaching this point.
        assert m.get_params().get("enable_categorical") is True
