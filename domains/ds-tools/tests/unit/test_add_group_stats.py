"""Tests for add_group_stats, within-group aggregate features merged back.

The CLTV agent filed `add_group_aggregation_features` as a tool_request
in 2026-04-20 ("Compute within-group statistics (mean, std, median,
count) for a column grouped by one or more categorical/binned columns,
then join back as new features"). This primitive is exactly that, with
the leak guards the audit highlighted.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import AddGroupStatsParams
from governor_ds_tools.tools.feature_eng import add_group_stats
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


def _f1_like_dataset(n: int = 200) -> pd.DataFrame:
    """Synthetic F1-ish frame: Driver + Race + LapTime."""
    rng = np.random.default_rng(0)
    drivers = rng.choice(["A", "B", "C", "D"], size=n)
    races = rng.choice(["R1", "R2", "R3"], size=n)
    laptime = rng.normal(90, 5, n)
    target = rng.integers(0, 2, n)
    return pd.DataFrame(
        {
            "Driver": drivers,
            "Race": races,
            "LapTime": laptime,
            "PitNextLap": target,
        }
    )


class TestAddGroupStatsBasic:
    def test_creates_named_columns_per_value_col_x_agg(self) -> None:
        df = _f1_like_dataset()
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver"],
                    value_cols=["LapTime"],
                    aggs=["mean", "std"],
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        # Naming convention: {prefix}{value}__{groups}_{agg}
        assert "grp_LapTime__Driver_mean" in out.columns
        assert "grp_LapTime__Driver_std" in out.columns
        # Original columns preserved
        assert "LapTime" in out.columns
        assert "Driver" in out.columns

    def test_per_group_mean_is_correct(self) -> None:
        df = pd.DataFrame(
            {
                "Driver": ["A", "A", "B", "B"],
                "LapTime": [90.0, 92.0, 100.0, 102.0],
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver"],
                    value_cols=["LapTime"],
                    aggs=["mean"],
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        # Driver A's two rows should both have mean=91
        a_rows = out[out["Driver"] == "A"]["grp_LapTime__Driver_mean"]
        assert all(a_rows == 91.0)
        b_rows = out[out["Driver"] == "B"]["grp_LapTime__Driver_mean"]
        assert all(b_rows == 101.0)

    def test_row_count_unchanged_after_merge(self) -> None:
        df = _f1_like_dataset(n=500)
        ledger = _ledger_with(df)

        async def _go() -> int:
            await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver", "Race"],
                    value_cols=["LapTime"],
                    aggs=["mean", "count"],
                ),
            )
            return len(await ledger.get("dataset"))

        assert asyncio.run(_go()) == 500

    def test_nunique_counts_distinct_values_per_group(self) -> None:
        # The mandatory-compound signal: how many tire compounds a driver
        # has used in a race. Driver A uses two compounds, B uses one.
        df = pd.DataFrame(
            {
                "Driver": ["A", "A", "A", "B", "B"],
                "Compound": ["SOFT", "SOFT", "HARD", "MEDIUM", "MEDIUM"],
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver"],
                    value_cols=["Compound"],
                    aggs=["nunique"],
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        col = "grp_Compound__Driver_nunique"
        assert col in out.columns
        assert all(out.loc[out["Driver"] == "A", col] == 2)
        assert all(out.loc[out["Driver"] == "B", col] == 1)

    def test_var_matches_pandas(self) -> None:
        df = pd.DataFrame(
            {
                "Driver": ["A", "A", "A", "B", "B", "B"],
                "LapTime": [90.0, 92.0, 94.0, 100.0, 100.0, 100.0],
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver"],
                    value_cols=["LapTime"],
                    aggs=["var"],
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        col = "grp_LapTime__Driver_var"
        # pandas default ddof=1 variance: A=[90,92,94] -> 4.0, B constant -> 0.
        assert all(out.loc[out["Driver"] == "A", col] == 4.0)
        assert all(out.loc[out["Driver"] == "B", col] == 0.0)

    def test_sanitizes_value_col_names_with_spaces(self) -> None:
        df = pd.DataFrame(
            {
                "Driver": ["A", "A", "B", "B"],
                "LapTime (s)": [90.0, 92.0, 100.0, 102.0],
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> list[str]:
            await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver"],
                    value_cols=["LapTime (s)"],
                    aggs=["mean"],
                ),
            )
            return list((await ledger.get("dataset")).columns)

        cols = asyncio.run(_go())
        # Space + parens collapse to underscores
        assert "grp_LapTime_s__Driver_mean" in cols


class TestAddGroupStatsLeakGuards:
    def test_refuses_target_col_in_value_cols(self) -> None:
        df = _f1_like_dataset()
        ledger = _ledger_with(df, target_col="PitNextLap")

        async def _go() -> str:
            result = await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver"],
                    value_cols=["PitNextLap"],  # the target
                    aggs=["mean"],
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "Error" in msg
        assert "PitNextLap" in msg
        assert "target_encode" in msg

    def test_refuses_workflow_group_col_in_group_cols(self) -> None:
        df = _f1_like_dataset()
        ledger = _ledger_with(df, group_col="Race")

        async def _go() -> str:
            result = await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Race"],  # is the CV holdout key
                    value_cols=["LapTime"],
                    aggs=["mean"],
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "Error" in msg
        assert "Race" in msg
        assert "NaN" in msg

    def test_refuses_workflow_group_col_in_compound_group_cols(self) -> None:
        # Even when group_cols=["Driver", "Race"], the Race entry alone
        # still produces all-NaN test rows for the per-(Driver, Race)
        # combinations that contain test-side Races.
        df = _f1_like_dataset()
        ledger = _ledger_with(df, group_col="Race")

        async def _go() -> str:
            result = await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver", "Race"],
                    value_cols=["LapTime"],
                    aggs=["mean"],
                ),
            )
            return result.message

        assert "Error" in asyncio.run(_go())

    def test_allows_non_holdout_group_when_group_col_set(self) -> None:
        # When workflow group_col=Race, grouping by Driver alone is fine.
        df = _f1_like_dataset()
        ledger = _ledger_with(df, group_col="Race")

        async def _go() -> str:
            result = await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver"],
                    value_cols=["LapTime"],
                    aggs=["mean"],
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "Error" not in msg

    def test_refuses_group_value_overlap(self) -> None:
        df = _f1_like_dataset()
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver"],
                    value_cols=["Driver"],
                    aggs=["mean"],
                ),
            )
            return result.message

        assert "both group_cols and value_cols" in asyncio.run(_go())


class TestAddGroupStatsSplitGuard:
    """Refuses when a downstream split is already committed, group
    stats computed across the full frame would leak test values into
    test rows' per-group aggregate features."""

    def test_refuses_when_train_data_exists(self) -> None:
        df = _f1_like_dataset()
        ledger = _ledger_with(df)

        async def _go() -> str:
            # Simulate a prior fit_*/resample that committed the split.
            await ledger.put("train_data", df.iloc[:150].copy())
            await ledger.put("test_data", df.iloc[150:].copy())
            result = await add_group_stats(
                ledger,
                AddGroupStatsParams(
                    dataset="dataset",
                    group_cols=["Driver"],
                    value_cols=["LapTime"],
                    aggs=["mean"],
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "Error" in msg
        assert "train_data" in msg
        assert "leakage" in msg.lower()


class TestAddGroupStatsValidation:
    @pytest.mark.parametrize(
        ("kwargs", "expected_msg_fragment"),
        [
            ({"group_cols": ["Missing"]}, "group_cols ['Missing'] not found"),
            ({"value_cols": ["Nope"]}, "value_cols ['Nope'] not found"),
            ({"group_cols": []}, "group_cols must be non-empty"),
            ({"value_cols": []}, "value_cols must be non-empty"),
            ({"aggs": []}, "aggs must be non-empty"),
        ],
    )
    def test_validation_errors(
        self,
        kwargs: dict[str, Any],
        expected_msg_fragment: str,
    ) -> None:
        df = _f1_like_dataset()
        ledger = _ledger_with(df)

        params_kwargs = {
            "dataset": "dataset",
            "group_cols": ["Driver"],
            "value_cols": ["LapTime"],
            "aggs": ["mean"],
        }
        params_kwargs.update(kwargs)

        async def _go() -> str:
            result = await add_group_stats(
                ledger,
                AddGroupStatsParams(**params_kwargs),
            )
            return result.message

        assert expected_msg_fragment in asyncio.run(_go())
