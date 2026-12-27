"""Tests for the winsorize_columns tool.

The 2026-05-17 F1 pit-stop run captured this as a tool_request, the
agent needed to clip extreme outliers in LapTime (s) (max 2507s vs
mean 91s, from safety-car / red-flag laps) but replace_values can't
match a range and log_transform reshapes the distribution rather than
clipping it. winsorize_columns covers the gap.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import WinsorizeColumnsParams
from governor_ds_tools.tools.cleaning import winsorize_columns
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
    def test_clips_both_tails_at_quantile_band(self) -> None:
        # 1..100. p01=1.99, p99=99.01. After clipping, every cell stays
        # inside [~2, ~99].
        df = pd.DataFrame({"x": list(range(1, 101))})
        ledger = _ledger_with(df)
        result = asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(
                    dataset="dataset",
                    columns=["x"],
                    lower_quantile=0.01,
                    upper_quantile=0.99,
                ),
            )
        )
        assert "Error:" not in result.message
        out = asyncio.run(_get(ledger))
        # One cell below p01 (the original 1) and one above p99 (the 100)
        # should be clipped to the band edge, that's 2 moved cells.
        assert "Clipped 2 cell(s)" in result.message
        assert out["x"].min() > 1
        assert out["x"].max() < 100

    def test_one_sided_upper_only(self) -> None:
        df = pd.DataFrame({"x": [1, 2, 3, 4, 100]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(
                    dataset="dataset",
                    columns=["x"],
                    upper_quantile=0.5,
                ),
            )
        )
        assert "Error:" not in result.message
        out = asyncio.run(_get(ledger))
        # p50 = 3 (median); values 4 and 100 clip to 3, while 1 and 2
        # below it stay put.
        assert out["x"].tolist() == [1, 2, 3, 3, 3]

    def test_rejects_lower_quantile_out_of_range(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(
                    dataset="dataset",
                    columns=["x"],
                    lower_quantile=1.5,
                ),
            )
        )
        assert "Error:" in result.message
        assert "lower_quantile" in result.message

    def test_rejects_inverted_band(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        ledger = _ledger_with(df)
        # lower=0.6, upper=0.4 → inversion.
        result = asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(
                    dataset="dataset",
                    columns=["x"],
                    lower_quantile=0.6,
                    upper_quantile=0.4,
                ),
            )
        )
        assert "Error:" in result.message
        assert "empty" in result.message or "inverted" in result.message


class TestHardLimitMode:
    def test_clip_max_only(self) -> None:
        df = pd.DataFrame({"lap_time": [85.0, 91.0, 105.0, 2507.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(
                    dataset="dataset",
                    columns=["lap_time"],
                    clip_max=200.0,
                ),
            )
        )
        assert "Error:" not in result.message
        out = asyncio.run(_get(ledger))
        assert out["lap_time"].tolist() == [85.0, 91.0, 105.0, 200.0]
        assert "Clipped 1 cell(s)" in result.message

    def test_clip_min_and_max(self) -> None:
        df = pd.DataFrame({"x": [-50.0, -10.0, 0.0, 10.0, 50.0]})
        ledger = _ledger_with(df)
        asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(
                    dataset="dataset",
                    columns=["x"],
                    clip_min=-20.0,
                    clip_max=20.0,
                ),
            )
        )
        out = asyncio.run(_get(ledger))
        assert out["x"].tolist() == [-20.0, -10.0, 0.0, 10.0, 20.0]

    def test_rejects_inverted_hard_limits(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(
                    dataset="dataset",
                    columns=["x"],
                    clip_min=10.0,
                    clip_max=5.0,
                ),
            )
        )
        assert "Error:" in result.message
        assert "clip_min" in result.message


class TestValidation:
    def test_rejects_both_modes_at_once(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(
                    dataset="dataset",
                    columns=["x"],
                    lower_quantile=0.01,
                    clip_max=10.0,
                ),
            )
        )
        assert "Error:" in result.message
        assert "either" in result.message.lower()

    def test_rejects_no_bounds(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(dataset="dataset", columns=["x"]),
            )
        )
        assert "Error:" in result.message
        assert "at least one bound" in result.message

    def test_rejects_missing_column(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(
                    dataset="dataset",
                    columns=["y"],
                    clip_max=10.0,
                ),
            )
        )
        assert "Error:" in result.message
        assert "['y']" in result.message

    def test_rejects_non_numeric_column(self) -> None:
        df = pd.DataFrame({"label": ["a", "b", "c"]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            winsorize_columns(
                ledger,
                WinsorizeColumnsParams(
                    dataset="dataset",
                    columns=["label"],
                    clip_max=10.0,
                ),
            )
        )
        assert "Error:" in result.message
        assert "numeric" in result.message


def test_preserves_nan_cells() -> None:
    df = pd.DataFrame({"x": [1.0, np.nan, 100.0, 2.0]})
    ledger = _ledger_with(df)
    asyncio.run(
        winsorize_columns(
            ledger,
            WinsorizeColumnsParams(
                dataset="dataset",
                columns=["x"],
                clip_max=10.0,
            ),
        )
    )
    out = asyncio.run(_get(ledger))
    assert pd.isna(out["x"].iloc[1])
    assert out["x"].iloc[2] == 10.0
