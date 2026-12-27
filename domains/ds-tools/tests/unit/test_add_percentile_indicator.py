"""Tests for the add_percentile_indicator tool.

Filed as a request_new_tool by the LLM in the 2026-05-21-13-11-53 F1
pit-stop run, citing the README's "top 1% safety-car indicator before
winsorizing" pattern. Pairs with winsorize_columns: indicator FIRST
to preserve the extreme-tail signal, then winsorize to clip the
source column.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import AddPercentileIndicatorParams
from governor_ds_tools.tools.cleaning import add_percentile_indicator
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_put())
    return ledger


async def _get(ledger: StateLedger) -> pd.DataFrame:
    return await ledger.get("dataset")


class TestPercentileMode:
    def test_top_1pct_indicator_above(self) -> None:
        # 1..100, top 1% threshold is p99 ≈ 99.01, so only value 100
        # passes the >= comparison.
        df = pd.DataFrame({"lap_time": list(range(1, 101))})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(
                    dataset="dataset",
                    column="lap_time",
                    quantile=0.99,
                    direction="above",
                ),
            )
        )
        assert "Error:" not in result.message
        out = asyncio.run(_get(ledger))
        assert "lap_time_above_p99" in out.columns
        assert out["lap_time_above_p99"].dtype.kind == "i"
        # value 100 is at/above p99 (≈99.01); flagged
        assert out.loc[out["lap_time"] == 100, "lap_time_above_p99"].iloc[0] == 1
        # value 50 is well below p99; not flagged
        assert out.loc[out["lap_time"] == 50, "lap_time_above_p99"].iloc[0] == 0
        assert "1 of 100 rows (1.0%)" in result.message

    def test_bottom_1pct_indicator_below(self) -> None:
        df = pd.DataFrame({"lap_time": list(range(1, 101))})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(
                    dataset="dataset",
                    column="lap_time",
                    quantile=0.01,
                    direction="below",
                ),
            )
        )
        assert "Error:" not in result.message
        out = asyncio.run(_get(ledger))
        assert "lap_time_below_p1" in out.columns
        assert out.loc[out["lap_time"] == 1, "lap_time_below_p1"].iloc[0] == 1
        assert out.loc[out["lap_time"] == 50, "lap_time_below_p1"].iloc[0] == 0

    def test_custom_output_name(self) -> None:
        df = pd.DataFrame({"x": list(range(1, 101))})
        ledger = _ledger_with(df)
        asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(
                    dataset="dataset",
                    column="x",
                    quantile=0.95,
                    direction="above",
                    output_name="x_safety_flag",
                ),
            )
        )
        out = asyncio.run(_get(ledger))
        assert "x_safety_flag" in out.columns
        assert "x_above_p95" not in out.columns

    def test_rejects_quantile_out_of_range(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(
                    dataset="dataset",
                    column="x",
                    quantile=1.5,
                ),
            )
        )
        assert "Error:" in result.message
        assert "(0.0, 1.0)" in result.message


class TestHardLimitMode:
    def test_threshold_above(self) -> None:
        df = pd.DataFrame({"lap_time": [85.0, 91.0, 105.0, 2507.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(
                    dataset="dataset",
                    column="lap_time",
                    threshold=200.0,
                    direction="above",
                ),
            )
        )
        assert "Error:" not in result.message
        out = asyncio.run(_get(ledger))
        # only the 2507 row is above 200
        assert out["lap_time_above_200.0"].tolist() == [0, 0, 0, 1]

    def test_threshold_below(self) -> None:
        df = pd.DataFrame({"x": [-50.0, -10.0, 0.0, 10.0, 50.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(
                    dataset="dataset",
                    column="x",
                    threshold=-20.0,
                    direction="below",
                ),
            )
        )
        assert "Error:" not in result.message
        out = asyncio.run(_get(ledger))
        # -50 and -20 (no, only -50) is below -20 inclusive
        assert out["x_below_-20.0"].tolist() == [1, 0, 0, 0, 0]


class TestValidation:
    def test_rejects_both_modes(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(
                    dataset="dataset",
                    column="x",
                    quantile=0.5,
                    threshold=10.0,
                ),
            )
        )
        assert "Error:" in result.message
        assert "either" in result.message.lower()

    def test_rejects_no_bound(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(dataset="dataset", column="x"),
            )
        )
        assert "Error:" in result.message

    def test_rejects_missing_column(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(
                    dataset="dataset",
                    column="missing",
                    quantile=0.5,
                ),
            )
        )
        assert "Error:" in result.message
        assert "missing" in result.message

    def test_rejects_non_numeric_column(self) -> None:
        df = pd.DataFrame({"label": ["a", "b", "c"]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(
                    dataset="dataset",
                    column="label",
                    quantile=0.5,
                ),
            )
        )
        assert "Error:" in result.message
        assert "numeric" in result.message

    def test_rejects_existing_output_name(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0], "x_flag": [0, 0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            add_percentile_indicator(
                ledger,
                AddPercentileIndicatorParams(
                    dataset="dataset",
                    column="x",
                    quantile=0.5,
                    output_name="x_flag",
                ),
            )
        )
        assert "Error:" in result.message
        assert "already exists" in result.message


def test_nan_cells_default_to_zero() -> None:
    df = pd.DataFrame({"x": [1.0, np.nan, 100.0, 2.0]})
    ledger = _ledger_with(df)
    asyncio.run(
        add_percentile_indicator(
            ledger,
            AddPercentileIndicatorParams(
                dataset="dataset",
                column="x",
                threshold=50.0,
                direction="above",
            ),
        )
    )
    out = asyncio.run(_get(ledger))
    # NaN -> 0; 100 > 50 -> 1; others 0
    assert out["x_above_50.0"].tolist() == [0, 0, 1, 0]


def test_paired_with_winsorize_preserves_extreme_signal() -> None:
    """End-to-end: indicator FIRST, then winsorize. The indicator
    survives the clip; the source column has its tails capped."""
    from governor_ds_tools.schemas import WinsorizeColumnsParams
    from governor_ds_tools.tools.cleaning import winsorize_columns

    df = pd.DataFrame({"lap_time": [85.0, 91.0, 105.0, 2507.0, 92.0, 90.0]})
    ledger = _ledger_with(df)

    asyncio.run(
        add_percentile_indicator(
            ledger,
            AddPercentileIndicatorParams(
                dataset="dataset",
                column="lap_time",
                threshold=200.0,
                direction="above",
                output_name="safety_car",
            ),
        )
    )
    asyncio.run(
        winsorize_columns(
            ledger,
            WinsorizeColumnsParams(
                dataset="dataset",
                columns=["lap_time"],
                clip_max=200.0,
            ),
        )
    )
    out = asyncio.run(_get(ledger))
    # extreme value clipped
    assert out["lap_time"].max() == 200.0
    # but the safety-car signal survived
    assert out["safety_car"].sum() == 1
    assert out.loc[3, "safety_car"] == 1  # the 2507 row
