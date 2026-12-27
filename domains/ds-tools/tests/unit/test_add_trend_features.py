"""Tests for add_trend_features, per-group OLS slope features.

Fills the slope/trend gap that neither add_group_stats (order-agnostic
mean/std/var) nor add_lag_features (rolling means only) could express.
The canonical s6e5 use is the slope of a stint's lap times vs LapNumber
,  a steepening trend is a pit precursor, surfaced as a documented lift
in the top public write-up that no existing primitive could compute.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import AddTrendFeaturesParams
from governor_ds_tools.tools.feature_eng import add_trend_features
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(
    df: pd.DataFrame,
    *,
    target_col: str | None = None,
    group_col: str | None = None,
) -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        if target_col:
            await ledger.put("_config_target_col", target_col)
        if group_col:
            await ledger.put("_config_group_col", group_col)

    asyncio.run(_setup())
    return ledger


def _run(ledger: StateLedger, params: AddTrendFeaturesParams) -> pd.DataFrame:
    async def _go() -> pd.DataFrame:
        await add_trend_features(ledger, params)
        return await ledger.get("dataset")

    return asyncio.run(_go())


def _msg(ledger: StateLedger, params: AddTrendFeaturesParams) -> str:
    async def _go() -> str:
        result = await add_trend_features(ledger, params)
        return result.message

    return asyncio.run(_go())


class TestAddTrendFeaturesBasic:
    def test_creates_named_slope_column(self) -> None:
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1, 2, 2, 2],
                "LapNumber": [1, 2, 3, 1, 2, 3],
                "LapTime": [90.0, 92.0, 94.0, 100.0, 98.0, 96.0],
            }
        )
        out = _run(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapTime"],
                order_col="LapNumber",
            ),
        )
        assert "trend_LapTime__Stint_slope_vs_LapNumber" in out.columns
        # Original columns preserved.
        assert {"Stint", "LapNumber", "LapTime"} <= set(out.columns)

    def test_slope_values_are_correct(self) -> None:
        # Stint 1 rises +2/lap, Stint 2 falls -2/lap.
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1, 2, 2, 2],
                "LapNumber": [1, 2, 3, 1, 2, 3],
                "LapTime": [90.0, 92.0, 94.0, 100.0, 98.0, 96.0],
            }
        )
        out = _run(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapTime"],
                order_col="LapNumber",
            ),
        )
        col = "trend_LapTime__Stint_slope_vs_LapNumber"
        s1 = out.loc[out["Stint"] == 1, col]
        s2 = out.loc[out["Stint"] == 2, col]
        assert np.allclose(s1, 2.0)
        assert np.allclose(s2, -2.0)

    def test_matches_numpy_polyfit_on_noisy_group(self) -> None:
        rng = np.random.default_rng(0)
        lap = np.arange(1, 21, dtype=float)
        laptime = 88.0 + 0.7 * lap + rng.normal(0, 0.3, size=lap.size)
        df = pd.DataFrame(
            {
                "Stint": np.ones(lap.size, dtype=int),
                "LapNumber": lap,
                "LapTime": laptime,
            }
        )
        out = _run(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapTime"],
                order_col="LapNumber",
            ),
        )
        expected = np.polyfit(lap, laptime, 1)[0]
        got = out["trend_LapTime__Stint_slope_vs_LapNumber"].iloc[0]
        assert got == pytest.approx(expected, rel=1e-6)

    def test_row_count_unchanged(self) -> None:
        rng = np.random.default_rng(1)
        n = 400
        df = pd.DataFrame(
            {
                "Stint": rng.integers(1, 5, n),
                "LapNumber": rng.integers(1, 30, n),
                "LapTime": rng.normal(90, 5, n),
            }
        )
        out = _run(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapTime"],
                order_col="LapNumber",
            ),
        )
        assert len(out) == n

    def test_multiple_value_cols_each_produce_a_column(self) -> None:
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1],
                "LapNumber": [1, 2, 3],
                "LapTime": [90.0, 92.0, 94.0],
                "Position": [5.0, 4.0, 3.0],
            }
        )
        out = _run(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapTime", "Position"],
                order_col="LapNumber",
            ),
        )
        assert "trend_LapTime__Stint_slope_vs_LapNumber" in out.columns
        assert "trend_Position__Stint_slope_vs_LapNumber" in out.columns

    def test_sanitizes_names_with_spaces(self) -> None:
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1],
                "Lap Number": [1, 2, 3],
                "LapTime (s)": [90.0, 92.0, 94.0],
            }
        )
        out = _run(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapTime (s)"],
                order_col="Lap Number",
            ),
        )
        assert "trend_LapTime_s__Stint_slope_vs_Lap_Number" in out.columns

    def test_reinvocation_is_idempotent(self) -> None:
        # Calling twice with identical params (retry / FE re-entry) must
        # overwrite the existing slope column cleanly, not crash or produce
        # `_x`/`_y` suffixed duplicates.
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1, 2, 2, 2],
                "LapNumber": [1, 2, 3, 1, 2, 3],
                "LapTime": [90.0, 92.0, 94.0, 100.0, 98.0, 96.0],
            }
        )
        ledger = _ledger_with(df)
        params = AddTrendFeaturesParams(
            dataset="dataset",
            group_cols=["Stint"],
            value_cols=["LapTime"],
            order_col="LapNumber",
        )

        async def _go() -> pd.DataFrame:
            await add_trend_features(ledger, params)
            await add_trend_features(ledger, params)
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        col = "trend_LapTime__Stint_slope_vs_LapNumber"
        # Exactly one slope column, no _x/_y suffixed duplicates.
        slope_cols = [c for c in out.columns if "slope" in c]
        assert slope_cols == [col]
        assert np.allclose(out.loc[out["Stint"] == 1, col], 2.0)

    def test_refuses_value_cols_that_sanitize_to_same_name(self) -> None:
        # 'LapTime (s)' and 'LapTime [s]' both sanitize to 'LapTime_s':
        # the two slope columns would collide. Refuse with a clear error.
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1],
                "LapNumber": [1, 2, 3],
                "LapTime (s)": [90.0, 92.0, 94.0],
                "LapTime [s]": [90.0, 92.0, 94.0],
            }
        )
        msg = _msg(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapTime (s)", "LapTime [s]"],
                order_col="LapNumber",
            ),
        )
        assert "Error" in msg
        assert "colliding" in msg


class TestAddTrendFeaturesUndefinedSlopes:
    def test_single_point_group_is_nan(self) -> None:
        # Stint 2 has one row -> slope undefined -> NaN.
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1, 2],
                "LapNumber": [1, 2, 3, 1],
                "LapTime": [90.0, 92.0, 94.0, 100.0],
            }
        )
        out = _run(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapTime"],
                order_col="LapNumber",
            ),
        )
        col = "trend_LapTime__Stint_slope_vs_LapNumber"
        assert out.loc[out["Stint"] == 2, col].isna().all()
        assert np.allclose(out.loc[out["Stint"] == 1, col], 2.0)

    def test_zero_x_variance_group_is_nan(self) -> None:
        # Stint 2's two rows share LapNumber=5 -> no x-variance -> NaN.
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 2, 2],
                "LapNumber": [1, 2, 5, 5],
                "LapTime": [90.0, 92.0, 100.0, 110.0],
            }
        )
        out = _run(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapTime"],
                order_col="LapNumber",
            ),
        )
        col = "trend_LapTime__Stint_slope_vs_LapNumber"
        assert out.loc[out["Stint"] == 2, col].isna().all()

    def test_message_reports_nan_count(self) -> None:
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1, 2],
                "LapNumber": [1, 2, 3, 1],
                "LapTime": [90.0, 92.0, 94.0, 100.0],
            }
        )
        msg = _msg(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapTime"],
                order_col="LapNumber",
            ),
        )
        assert "NaN" in msg


class TestAddTrendFeaturesLeakGuards:
    def test_refuses_target_in_value_cols(self) -> None:
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1],
                "LapNumber": [1, 2, 3],
                "PitNextLap": [0, 0, 1],
            }
        )
        msg = _msg(
            _ledger_with(df, target_col="PitNextLap"),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["PitNextLap"],
                order_col="LapNumber",
            ),
        )
        assert "Error" in msg
        assert "PitNextLap" in msg

    def test_refuses_workflow_group_col(self) -> None:
        df = pd.DataFrame(
            {
                "Race": ["R1", "R1", "R1"],
                "LapNumber": [1, 2, 3],
                "LapTime": [90.0, 92.0, 94.0],
            }
        )
        msg = _msg(
            _ledger_with(df, group_col="Race"),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Race"],
                value_cols=["LapTime"],
                order_col="LapNumber",
            ),
        )
        assert "Error" in msg
        assert "NaN" in msg

    def test_refuses_when_split_committed(self) -> None:
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1, 2, 2, 2],
                "LapNumber": [1, 2, 3, 1, 2, 3],
                "LapTime": [90.0, 92.0, 94.0, 100.0, 98.0, 96.0],
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> str:
            await ledger.put("train_data", df.iloc[:4].copy())
            await ledger.put("test_data", df.iloc[4:].copy())
            result = await add_trend_features(
                ledger,
                AddTrendFeaturesParams(
                    dataset="dataset",
                    group_cols=["Stint"],
                    value_cols=["LapTime"],
                    order_col="LapNumber",
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "Error" in msg
        assert "train_data" in msg
        assert "leakage" in msg.lower()

    def test_refuses_order_col_in_value_cols(self) -> None:
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1],
                "LapNumber": [1, 2, 3],
            }
        )
        msg = _msg(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["Stint"],
                value_cols=["LapNumber"],
                order_col="LapNumber",
            ),
        )
        assert "Error" in msg
        assert "value_cols" in msg

    def test_refuses_order_col_in_group_cols(self) -> None:
        df = pd.DataFrame(
            {
                "LapNumber": [1, 2, 3],
                "LapTime": [90.0, 92.0, 94.0],
            }
        )
        msg = _msg(
            _ledger_with(df),
            AddTrendFeaturesParams(
                dataset="dataset",
                group_cols=["LapNumber"],
                value_cols=["LapTime"],
                order_col="LapNumber",
            ),
        )
        assert "Error" in msg
        assert "constant within each group" in msg


class TestAddTrendFeaturesValidation:
    @pytest.mark.parametrize(
        ("kwargs", "fragment"),
        [
            ({"group_cols": ["Missing"]}, "group_cols ['Missing'] not found"),
            ({"value_cols": ["Nope"]}, "value_cols ['Nope'] not found"),
            ({"order_col": "Ghost"}, "order_col 'Ghost' not found"),
        ],
    )
    def test_validation_errors(self, kwargs: dict[str, Any], fragment: str) -> None:
        df = pd.DataFrame(
            {
                "Stint": [1, 1, 1],
                "LapNumber": [1, 2, 3],
                "LapTime": [90.0, 92.0, 94.0],
            }
        )
        base = {
            "dataset": "dataset",
            "group_cols": ["Stint"],
            "value_cols": ["LapTime"],
            "order_col": "LapNumber",
        }
        base.update(kwargs)
        msg = _msg(_ledger_with(df), AddTrendFeaturesParams(**base))
        assert fragment in msg
