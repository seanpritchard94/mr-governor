"""Tests for the cleaning / merge fixes from the
2026-04-22-14-08-32-store-sales run review:

1. ``impute_knn`` row-count guard, the run was killed by the MCP
   client's 5-minute read-timeout when KNN was asked to impute on a
   3M-row frame. A guard at 100K rows gives the caller an actionable
   error instead of a silent session teardown.
2. ``aggregate_dataset``, new tool. The specialist explicitly asked
   for it (``request_new_tool``) after hitting the holidays_events
   many-rows-per-date problem. Collapses an auxiliary lookup to
   one-row-per-key so ``merge_datasets`` doesn't have to fall back to
   the lossy ``on_right_duplicates='first'``.
3. ``replace_values`` numeric promotion, when every mapping target
   is numeric and the result has no unmapped strings, promote the
   column dtype from ``object`` to ``float64``. Saves the two extra
   ``cast_dtype`` calls the run burned after remapping
   ``holidays_events.type`` from strings to ints.
4. ``merge_datasets(rename_right=...)``, disambiguate column-name
   collisions at merge time rather than carrying pandas-suffixed
   ``type_x`` / ``type_y`` pairs downstream.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from governor_mcp_kit.ledger import StateLedger


def _ledger_with(**frames: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        for name, df in frames.items():
            await ledger.put(name, df)

    asyncio.run(_setup())
    return ledger


# ---------------------------------------------------------------------------
# impute_knn row-count guard
# ---------------------------------------------------------------------------


class TestImputeKnnRowGuard:
    def test_refuses_above_row_threshold(self) -> None:
        from governor_ds_tools.schemas import ImputeKnnParams
        from governor_ds_tools.tools.cleaning import (
            _IMPUTE_KNN_MAX_ROWS,
            impute_knn,
        )

        n = _IMPUTE_KNN_MAX_ROWS + 1
        df = pd.DataFrame(
            {
                "x": np.concatenate([np.full(10, np.nan), np.arange(n - 10).astype(float)]),
                "y": np.arange(n).astype(float),
            }
        )
        ledger = _ledger_with(dataset=df)

        async def _go() -> str:
            result = await impute_knn(
                ledger,
                ImputeKnnParams(dataset="dataset", columns=["x"]),
            )
            return result.message

        msg = asyncio.run(_go())
        assert msg.startswith("Error")
        assert str(n) in msg or f"{n:,}" in msg
        assert "impute_nulls" in msg

    def test_still_works_below_threshold(self) -> None:
        from governor_ds_tools.schemas import ImputeKnnParams
        from governor_ds_tools.tools.cleaning import impute_knn

        df = pd.DataFrame(
            {
                "x": [1.0, 2.0, np.nan, 4.0, 5.0] * 20,
                "y": [1.0, 2.0, 3.0, 4.0, 5.0] * 20,
            }
        )
        ledger = _ledger_with(dataset=df)

        async def _go() -> tuple[str, pd.DataFrame]:
            result = await impute_knn(
                ledger,
                ImputeKnnParams(dataset="dataset", columns=["x"]),
            )
            return result.message, await ledger.get("dataset")

        msg, out = asyncio.run(_go())
        assert "Error" not in msg
        assert out["x"].isna().sum() == 0


# ---------------------------------------------------------------------------
# aggregate_dataset
# ---------------------------------------------------------------------------


class TestAggregateDataset:
    def test_collapses_multi_row_per_key(self) -> None:
        """The holidays_events shape: 3 rows for 2017-01-01 (National,
        Regional, Local) collapse to one row via max(type)/max(locale)."""
        from governor_ds_tools.schemas import AggregateDatasetParams
        from governor_ds_tools.tools.feature_eng import (
            aggregate_dataset,
        )

        df = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2017-01-01", "2017-01-01", "2017-01-01", "2017-02-14"],
                ),
                "type": [1, 1, 2, 1],  # higher int == higher impact
                "locale": [2, 1, 0, 2],  # National=2, Regional=1, Local=0
                "transferred": [0, 0, 0, 1],
            }
        )
        ledger = _ledger_with(holidays=df)

        async def _go() -> tuple[str, pd.DataFrame]:
            result = await aggregate_dataset(
                ledger,
                AggregateDatasetParams(
                    dataset="holidays",
                    groupby=["date"],
                    aggregations={
                        "type": "max",
                        "locale": "max",
                        "transferred": "max",
                    },
                ),
            )
            return result.message, await ledger.get("holidays")

        msg, out = asyncio.run(_go())
        assert "Error" not in msg
        assert len(out) == 2
        row_jan = out[out["date"] == pd.Timestamp("2017-01-01")].iloc[0]
        # max across the three Jan-1 rows
        assert int(row_jan["type"]) == 2
        assert int(row_jan["locale"]) == 2
        # Message reports the row-count reduction so the caller sees it.
        assert "4" in msg
        assert "2" in msg

    def test_errors_on_missing_groupby_column(self) -> None:
        from governor_ds_tools.schemas import AggregateDatasetParams
        from governor_ds_tools.tools.feature_eng import (
            aggregate_dataset,
        )

        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        ledger = _ledger_with(dataset=df)

        async def _go() -> str:
            result = await aggregate_dataset(
                ledger,
                AggregateDatasetParams(
                    dataset="dataset",
                    groupby=["nonexistent"],
                    aggregations={"b": "sum"},
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert msg.startswith("Error")
        assert "nonexistent" in msg

    def test_errors_on_empty_aggregations(self) -> None:
        from governor_ds_tools.schemas import AggregateDatasetParams
        from governor_ds_tools.tools.feature_eng import (
            aggregate_dataset,
        )

        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        ledger = _ledger_with(dataset=df)

        async def _go() -> str:
            result = await aggregate_dataset(
                ledger,
                AggregateDatasetParams(
                    dataset="dataset",
                    groupby=["a"],
                    aggregations={},
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert msg.startswith("Error")
        assert "empty" in msg or "aggregations" in msg

    def test_errors_when_column_is_both_groupby_and_agg(self) -> None:
        from governor_ds_tools.schemas import AggregateDatasetParams
        from governor_ds_tools.tools.feature_eng import (
            aggregate_dataset,
        )

        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        ledger = _ledger_with(dataset=df)

        async def _go() -> str:
            result = await aggregate_dataset(
                ledger,
                AggregateDatasetParams(
                    dataset="dataset",
                    groupby=["a"],
                    aggregations={"a": "max"},
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert msg.startswith("Error")
        assert "a" in msg

    def test_coerces_non_bool_to_bool_for_any_all(self) -> None:
        """`any`/`all` need truthy input, ints-as-bools should still
        reduce rather than tripping a pandas TypeError."""
        from governor_ds_tools.schemas import AggregateDatasetParams
        from governor_ds_tools.tools.feature_eng import (
            aggregate_dataset,
        )

        df = pd.DataFrame(
            {
                "date": ["2017-01-01", "2017-01-01", "2017-02-14"],
                "transferred": [0, 1, 0],  # int, not bool
            }
        )
        ledger = _ledger_with(holidays=df)

        async def _go() -> pd.DataFrame:
            await aggregate_dataset(
                ledger,
                AggregateDatasetParams(
                    dataset="holidays",
                    groupby=["date"],
                    aggregations={"transferred": "any"},
                ),
            )
            return await ledger.get("holidays")

        out = asyncio.run(_go())
        jan = out[out["date"] == "2017-01-01"].iloc[0]
        feb = out[out["date"] == "2017-02-14"].iloc[0]
        assert bool(jan["transferred"]) is True
        assert bool(feb["transferred"]) is False

    def test_writes_to_result_name_when_provided(self) -> None:
        from governor_ds_tools.schemas import AggregateDatasetParams
        from governor_ds_tools.tools.feature_eng import (
            aggregate_dataset,
        )

        df = pd.DataFrame({"k": [1, 1, 2], "v": [10, 20, 30]})
        ledger = _ledger_with(source=df)

        async def _go() -> tuple[pd.DataFrame, pd.DataFrame]:
            await aggregate_dataset(
                ledger,
                AggregateDatasetParams(
                    dataset="source",
                    groupby=["k"],
                    aggregations={"v": "sum"},
                    result_name="agg",
                ),
            )
            return await ledger.get("source"), await ledger.get("agg")

        source, agg = asyncio.run(_go())
        assert len(source) == 3
        assert len(agg) == 2
        assert int(agg[agg["k"] == 1]["v"].iloc[0]) == 30


# ---------------------------------------------------------------------------
# replace_values numeric-dtype promotion
# ---------------------------------------------------------------------------


class TestReplaceValuesNumericPromotion:
    def test_string_to_int_mapping_promotes_dtype(self) -> None:
        """After remapping all string categories to ints, the resulting
        column should be numeric, not object, so the next
        impute_nulls(mean) won't no-op."""
        from governor_ds_tools.schemas import ReplaceValuesParams
        from governor_ds_tools.tools.cleaning import replace_values

        df = pd.DataFrame(
            {
                "holiday_type": [
                    "Holiday",
                    "Transfer",
                    "Event",
                    "Work Day",
                    "Holiday",
                ],
            }
        )
        ledger = _ledger_with(dataset=df)

        async def _go() -> tuple[str, pd.DataFrame]:
            result = await replace_values(
                ledger,
                ReplaceValuesParams(
                    dataset="dataset",
                    column="holiday_type",
                    mapping={
                        "Holiday": 1,
                        "Transfer": 1,
                        "Event": 2,
                        "Work Day": 0,
                    },
                ),
            )
            return result.message, await ledger.get("dataset")

        msg, out = asyncio.run(_go())
        assert pd.api.types.is_numeric_dtype(out["holiday_type"])
        # Message reports the dtype promotion so the caller sees it.
        assert "promoted" in msg.lower()

    def test_stays_object_when_unmapped_strings_remain(self) -> None:
        """If the mapping doesn't cover every value, some strings stay
        in the column. Promoting to numeric would turn them into NaN
        silently. Better to leave as object and let the caller decide."""
        from governor_ds_tools.schemas import ReplaceValuesParams
        from governor_ds_tools.tools.cleaning import replace_values

        df = pd.DataFrame(
            {
                "col": ["a", "b", "c", "d"],  # only a/b get remapped
            }
        )
        ledger = _ledger_with(dataset=df)

        async def _go() -> tuple[str, pd.DataFrame]:
            result = await replace_values(
                ledger,
                ReplaceValuesParams(
                    dataset="dataset",
                    column="col",
                    mapping={"a": 1, "b": 2},
                ),
            )
            return result.message, await ledger.get("dataset")

        msg, out = asyncio.run(_go())
        # Stays non-numeric because c/d survived as strings.
        assert not pd.api.types.is_numeric_dtype(out["col"])
        assert "promoted" not in msg.lower()

    def test_string_mapping_does_not_promote(self) -> None:
        """Mapping with string targets (e.g. label cleanup) should not
        try to coerce to numeric, the column's meaningfully a string."""
        from governor_ds_tools.schemas import ReplaceValuesParams
        from governor_ds_tools.tools.cleaning import replace_values

        df = pd.DataFrame({"col": ["foo", "bar", "foo"]})
        ledger = _ledger_with(dataset=df)

        async def _go() -> pd.DataFrame:
            await replace_values(
                ledger,
                ReplaceValuesParams(
                    dataset="dataset",
                    column="col",
                    mapping={"foo": "FOO", "bar": "BAR"},
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        assert not pd.api.types.is_numeric_dtype(out["col"])
        assert list(out["col"]) == ["FOO", "BAR", "FOO"]

    def test_mixed_int_float_mapping_promotes(self) -> None:
        """Remap with mixed int/float targets, still a valid numeric
        promotion since both are numeric."""
        from governor_ds_tools.schemas import ReplaceValuesParams
        from governor_ds_tools.tools.cleaning import replace_values

        df = pd.DataFrame({"col": ["low", "mid", "high"]})
        ledger = _ledger_with(dataset=df)

        async def _go() -> pd.DataFrame:
            await replace_values(
                ledger,
                ReplaceValuesParams(
                    dataset="dataset",
                    column="col",
                    mapping={"low": 0, "mid": 0.5, "high": 1},
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        assert pd.api.types.is_numeric_dtype(out["col"])
        assert out["col"].tolist() == [0.0, 0.5, 1.0]


# ---------------------------------------------------------------------------
# merge_datasets rename_right
# ---------------------------------------------------------------------------


class TestMergeDatasetsRenameRight:
    def test_rename_right_prevents_suffix_collision(self) -> None:
        """stores.type and holidays.type both merge into primary:
        without rename_right pandas suffixes to type_x/type_y."""
        from governor_ds_tools.schemas import MergeDatasetsParams
        from governor_ds_tools.tools.feature_eng import (
            merge_datasets,
        )

        left = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "type": ["A", "B", "A"],  # primary's pre-existing `type`
                "date": ["2017-01-01", "2017-02-01", "2017-03-01"],
            }
        )
        right = pd.DataFrame(
            {
                "date": ["2017-01-01", "2017-02-01", "2017-03-01"],
                "type": [1, 2, 1],  # holiday's `type` with the same name
            }
        )
        ledger = _ledger_with(dataset=left, holidays=right)

        async def _go() -> tuple[str, pd.DataFrame]:
            result = await merge_datasets(
                ledger,
                MergeDatasetsParams(
                    left="dataset",
                    right="holidays",
                    on=["date"],
                    rename_right={"type": "holiday_type"},
                ),
            )
            return result.message, await ledger.get("dataset")

        msg, out = asyncio.run(_go())
        assert "Error" not in msg
        assert "type_x" not in out.columns
        assert "type_y" not in out.columns
        assert "type" in out.columns  # primary's preserved
        assert "holiday_type" in out.columns  # right renamed
        assert "Renamed right columns" in msg

    def test_rename_right_rejects_missing_column(self) -> None:
        from governor_ds_tools.schemas import MergeDatasetsParams
        from governor_ds_tools.tools.feature_eng import (
            merge_datasets,
        )

        left = pd.DataFrame({"id": [1, 2], "date": ["x", "y"]})
        right = pd.DataFrame({"date": ["x", "y"], "val": [1, 2]})
        ledger = _ledger_with(dataset=left, aux=right)

        async def _go() -> str:
            result = await merge_datasets(
                ledger,
                MergeDatasetsParams(
                    left="dataset",
                    right="aux",
                    on=["date"],
                    rename_right={"nonexistent": "other"},
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert msg.startswith("Error")
        assert "nonexistent" in msg

    def test_rename_right_rejects_post_rename_collision(self) -> None:
        """If renaming still collides with an existing left column, the
        caller picked a bad target, error out rather than suffix."""
        from governor_ds_tools.schemas import MergeDatasetsParams
        from governor_ds_tools.tools.feature_eng import (
            merge_datasets,
        )

        left = pd.DataFrame(
            {
                "id": [1, 2],
                "date": ["x", "y"],
                "already_there": [0, 0],
            }
        )
        right = pd.DataFrame({"date": ["x", "y"], "val": [1, 2]})
        ledger = _ledger_with(dataset=left, aux=right)

        async def _go() -> str:
            result = await merge_datasets(
                ledger,
                MergeDatasetsParams(
                    left="dataset",
                    right="aux",
                    on=["date"],
                    rename_right={"val": "already_there"},
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert msg.startswith("Error")
        assert "already_there" in msg

    def test_rename_right_rejects_renaming_away_join_key(self) -> None:
        """Renaming a join column away breaks the merge, right would
        no longer have the `on` key at all. Catch it up front with a
        targeted error instead of a pandas KeyError."""
        from governor_ds_tools.schemas import MergeDatasetsParams
        from governor_ds_tools.tools.feature_eng import (
            merge_datasets,
        )

        left = pd.DataFrame({"id": [1, 2], "date": ["x", "y"]})
        right = pd.DataFrame({"date": ["x", "y"], "val": [1, 2]})
        ledger = _ledger_with(dataset=left, aux=right)

        async def _go() -> str:
            result = await merge_datasets(
                ledger,
                MergeDatasetsParams(
                    left="dataset",
                    right="aux",
                    on=["date"],
                    rename_right={"date": "new_date"},
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert msg.startswith("Error")
        assert "date" in msg
        assert "join" in msg.lower()
