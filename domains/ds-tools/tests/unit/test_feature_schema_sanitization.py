"""Tests for the schema-check name-sanitization fix.

The 2026-05-20 F1 pit-stop run had every calc_metrics call fail with
"Missing from dataset (model expects): ['LapTime_(s)']. Present in
dataset (model never saw): ['LapTime (s)']", LightGBM internally
replaces whitespace with underscore in its stored ``feature_names_in_``
but the dataset retained the original column name. LightGBM itself
accepts both forms at predict, so the byte-equal schema check was a
false positive that triggered 4 spurious FE↔Modeling backtracks.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from governor_ds_tools.schemas import CalcMetricsParams
from governor_ds_tools.tools.evaluation import (
    _check_feature_schema,
    _normalize_tree_feature_name,
    calc_metrics,
)
from governor_mcp_kit.ledger import StateLedger


class TestNormalize:
    def test_whitespace_to_underscore(self) -> None:
        assert _normalize_tree_feature_name("LapTime (s)") == "LapTime_(s)"

    def test_multiple_spaces_collapse(self) -> None:
        assert _normalize_tree_feature_name("a  b   c") == "a_b_c"

    def test_already_sanitized_unchanged(self) -> None:
        assert _normalize_tree_feature_name("LapTime_(s)") == "LapTime_(s)"

    def test_no_whitespace_unchanged(self) -> None:
        assert _normalize_tree_feature_name("driver_id") == "driver_id"

    def test_tabs_and_newlines(self) -> None:
        assert _normalize_tree_feature_name("a\tb\nc") == "a_b_c"


class TestSchemaCheckTolerantOfLightgbmSanitization:
    """The schema check should treat LightGBM's stored sanitized names
    as equivalent to the original column names in the dataset."""

    def _fit_lgbm_with_whitespace_col(self) -> LGBMClassifier:
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "LapTime (s)": rng.normal(size=200),
                "b": rng.normal(size=200),
            }
        )
        y = (df["LapTime (s)"] > 0).astype(int)
        return LGBMClassifier(n_estimators=5, verbose=-1).fit(df, y)

    def test_lightgbm_model_with_whitespace_column_passes_schema_check(self) -> None:
        model = self._fit_lgbm_with_whitespace_col()
        # Sanity: the model stores the sanitized form.
        assert "LapTime_(s)" in list(model.feature_names_in_)
        # Dataset has the original form; schema check should still pass.
        err = _check_feature_schema(model, ["LapTime (s)", "b"], "test")
        assert err is None

    def test_real_mismatch_still_reported(self) -> None:
        model = self._fit_lgbm_with_whitespace_col()
        # A genuinely different column set should still surface as an error.
        err = _check_feature_schema(model, ["LapTime (s)", "totally_different"], "test")
        assert err is not None
        assert "totally_different" in err

    def test_xgboost_unaffected(self) -> None:
        # XGBoost preserves the original name in feature_names_in_, so
        # the normalization is a no-op for it.
        from xgboost import XGBClassifier

        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "LapTime (s)": rng.normal(size=200),
                "b": rng.normal(size=200),
            }
        )
        y = (df["LapTime (s)"] > 0).astype(int)
        model = XGBClassifier(n_estimators=5).fit(df, y)
        err = _check_feature_schema(model, ["LapTime (s)", "b"], "test")
        assert err is None


def test_calc_metrics_succeeds_after_lightgbm_fit_with_whitespace_col() -> None:
    """End-to-end: a LightGBM model trained on a column with whitespace
    in its name no longer trips the schema check on calc_metrics."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "LapTime (s)": rng.normal(size=n),
            "b": rng.normal(size=n),
            "y": (rng.normal(size=n) > 0).astype(int),
        }
    )
    test = df.iloc[:100].copy()
    model = LGBMClassifier(n_estimators=5, verbose=-1).fit(
        df[["LapTime (s)", "b"]],
        df["y"],
    )

    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("test_data", test)
        await ledger.put("model", model)
        await ledger.put("_config_target_metric", "roc_auc")

    asyncio.run(_setup())
    result = asyncio.run(
        calc_metrics(
            ledger,
            CalcMetricsParams(model="model", target_col="y"),
        )
    )
    assert "Error:" not in result.message, result.message
    assert "N/A" not in result.message
