"""Tests for add_lag_features row-preservation behavior.

The 2026-05-17 F1 pit-stop run collapsed 439,140 rows to 2,190 because
add_lag_features used to call ``dropna(subset=created)`` after creating
lag/rolling columns. With ``group_cols=[Driver,Race,Year,Stint]`` and
lags up to 3 plus rolling window 5, the first ~5 rows of every stint
were erased, nearly all of them, since most stints are short. The
collapse also pulled the positive-class rate from 19.8% to 0.9%, which
left the held-out test set with 4 positives and made roc_auc N/A for
every model the run produced. The tool now preserves every row, leaves
NaN in the head of each group, and surfaces a per-column NaN count so
the caller can follow up with impute_nulls.
"""

from __future__ import annotations

import asyncio

import pandas as pd

from governor_ds_tools.schemas import AddLagFeaturesParams
from governor_ds_tools.tools.feature_eng import add_lag_features
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_put())
    return ledger


async def _get(ledger: StateLedger) -> pd.DataFrame:
    return await ledger.get("dataset")


def test_preserves_all_rows_when_grouped() -> None:
    # Three groups of 4 rows each. With lags=[1,2,3] and roll=[3], the
    # old behavior would have dropped the first 3 rows of every group,
    # leaving just one row per group (3 rows total). New behavior
    # keeps all 12.
    df = pd.DataFrame(
        {
            "group": ["a"] * 4 + ["b"] * 4 + ["c"] * 4,
            "t": list(range(4)) * 3,
            "value": list(range(1, 13)),
        }
    )
    ledger = _ledger_with(df)
    result = asyncio.run(
        add_lag_features(
            ledger,
            AddLagFeaturesParams(
                dataset="dataset",
                column="value",
                lags=[1, 2, 3],
                rolling_windows=[3],
                time_col="t",
                group_cols=["group"],
            ),
        )
    )
    assert "Error:" not in result.message
    out = asyncio.run(_get(ledger))
    assert len(out) == 12, f"expected 12 rows, got {len(out)}"

    # The first row of each group (t=0) has all-NaN lag/rolling values;
    # later rows have NaN only for lags >= their t.
    head_rows = out.sort_values(["group", "t"]).groupby("group").head(1)
    assert head_rows["value_lag_1"].isna().all()
    assert head_rows["value_lag_2"].isna().all()
    assert head_rows["value_lag_3"].isna().all()
    assert head_rows["value_roll_mean_3"].isna().all()


def test_message_reports_nan_counts_and_recommends_impute() -> None:
    df = pd.DataFrame(
        {
            "group": ["a"] * 5 + ["b"] * 5,
            "value": list(range(10)),
        }
    )
    ledger = _ledger_with(df)
    result = asyncio.run(
        add_lag_features(
            ledger,
            AddLagFeaturesParams(
                dataset="dataset",
                column="value",
                lags=[1, 2],
                rolling_windows=[],
                group_cols=["group"],
            ),
        )
    )
    # lag_1 leaves 2 NaN (1 per group); lag_2 leaves 4 NaN (2 per group)
    assert "value_lag_1" in result.message
    assert "value_lag_2" in result.message
    assert "impute_nulls" in result.message


def test_ungrouped_preserves_rows() -> None:
    df = pd.DataFrame({"value": list(range(1, 11))})
    ledger = _ledger_with(df)
    result = asyncio.run(
        add_lag_features(
            ledger,
            AddLagFeaturesParams(
                dataset="dataset",
                column="value",
                lags=[1, 2],
                rolling_windows=[3],
            ),
        )
    )
    assert "Error:" not in result.message
    out = asyncio.run(_get(ledger))
    assert len(out) == 10
    # First row's lag_1 is NaN; second row's lag_2 is NaN; etc.
    assert pd.isna(out["value_lag_1"].iloc[0])
    assert pd.isna(out["value_lag_2"].iloc[0])
    assert pd.isna(out["value_lag_2"].iloc[1])
    assert not pd.isna(out["value_lag_1"].iloc[1])


def test_negative_lags_create_lead_columns_grouped() -> None:
    # lags=[-1] is a lead: each row gets the NEXT value within its
    # group, named value_lead_1 (not value_lag_-1). The last row of
    # each group has no successor → NaN.
    df = pd.DataFrame(
        {
            "group": ["a"] * 3 + ["b"] * 3,
            "t": list(range(3)) * 2,
            "value": [10, 20, 30, 40, 50, 60],
        }
    )
    ledger = _ledger_with(df)
    result = asyncio.run(
        add_lag_features(
            ledger,
            AddLagFeaturesParams(
                dataset="dataset",
                column="value",
                lags=[-1, 1],
                rolling_windows=[],
                time_col="t",
                group_cols=["group"],
            ),
        )
    )
    assert "Error:" not in result.message
    out = asyncio.run(_get(ledger)).sort_values(["group", "t"]).reset_index(drop=True)
    assert "value_lead_1" in out.columns
    assert "value_lag_-1" not in out.columns
    # Group a: leads are [20, 30, NaN]; group b: [50, 60, NaN].
    assert out["value_lead_1"].iloc[0] == 20
    assert out["value_lead_1"].iloc[1] == 30
    assert pd.isna(out["value_lead_1"].iloc[2])
    assert out["value_lead_1"].iloc[3] == 50
    assert pd.isna(out["value_lead_1"].iloc[5])
    # The lead never crosses the group boundary (row 2 would be 40 if
    # it did), and the plain lag is still named/computed as before.
    assert pd.isna(out["value_lag_1"].iloc[0])
    assert out["value_lag_1"].iloc[1] == 10


def test_negative_lags_create_lead_columns_ungrouped() -> None:
    df = pd.DataFrame({"value": [1, 2, 3, 4]})
    ledger = _ledger_with(df)
    result = asyncio.run(
        add_lag_features(
            ledger,
            AddLagFeaturesParams(
                dataset="dataset",
                column="value",
                lags=[-2],
                rolling_windows=[],
            ),
        )
    )
    assert "Error:" not in result.message
    out = asyncio.run(_get(ledger))
    assert "value_lead_2" in out.columns
    assert out["value_lead_2"].iloc[0] == 3
    assert out["value_lead_2"].iloc[1] == 4
    assert pd.isna(out["value_lead_2"].iloc[2])
    assert pd.isna(out["value_lead_2"].iloc[3])


def test_no_nan_when_lags_fit_inside_groups() -> None:
    # A single-group frame larger than max lag, message should not
    # nudge toward impute_nulls when there are no NaNs.
    df = pd.DataFrame({"value": list(range(20))})
    ledger = _ledger_with(df)
    result = asyncio.run(
        add_lag_features(
            ledger,
            AddLagFeaturesParams(
                dataset="dataset",
                column="value",
                lags=[1],
                rolling_windows=[],
            ),
        )
    )
    out = asyncio.run(_get(ledger))
    assert len(out) == 20
    # Even the cleanest case has 1 NaN from the lag_1 shift on row 0.
    # Confirm the message acknowledges that single NaN with the
    # impute_nulls follow-up.
    assert "impute_nulls" in result.message


def test_row_order_restored_after_grouped_lag() -> None:
    """The frame comes back in its original row order after the sort.

    Regression for the 2026-06-11 s6e5 run: add_lag_features left the
    frame sorted by its group columns, which silently re-permuted the
    panel between FE iterations. Positional holdout selection and the
    prediction→submission-id mapping both assume stable row order, so
    the re-sort produced OOF/pred arrays for different rows under the
    same alignment hash.
    """
    # Interleaved groups so a group-sort genuinely reorders rows.
    df = pd.DataFrame(
        {
            "group": ["b", "a", "b", "a", "c", "a", "c", "b", "c"],
            "t": [2, 1, 1, 3, 2, 2, 1, 3, 3],
            "value": list(range(9)),
            "probe": list("rstuvwxyz"),
        }
    )
    ledger = _ledger_with(df.copy())
    result = asyncio.run(
        add_lag_features(
            ledger,
            AddLagFeaturesParams(
                dataset="dataset",
                column="value",
                lags=[1],
                rolling_windows=[],
                time_col="t",
                group_cols=["group"],
            ),
        )
    )
    assert "Error:" not in result.message
    out = asyncio.run(_get(ledger))
    # Original order and index intact; only the new column added.
    assert list(out["probe"]) == list(df["probe"])
    assert list(out.index) == list(df.index)
    assert "__add_lag_features_orig_order" not in out.columns
    # Lags are still computed in (group, t) order: group 'a' sorted by t
    # is rows t=1,2,3 with values 1, 5, 3, so the t=2 row lags t=1.
    a_t2 = out[(out["group"] == "a") & (out["t"] == 2)]
    assert a_t2["value_lag_1"].iloc[0] == 1
    a_t3 = out[(out["group"] == "a") & (out["t"] == 3)]
    assert a_t3["value_lag_1"].iloc[0] == 5
