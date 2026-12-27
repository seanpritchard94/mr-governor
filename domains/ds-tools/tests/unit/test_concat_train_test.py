"""Tests for ``concat_train_test`` / ``split_off_unlabelled`` and the resample guard.

Motivated by the 2026-05-28 s6e5 run that demonstrated the "spray each
FE operation on both frames separately" anti-pattern: label_encode
produced incompatible integer mappings between train and test, and
add_lag_features within (Driver, Race, Year, Stint) missed interleaved
siblings. The transductive-FE workflow is concat → FE on unified frame
→ split_off_unlabelled → resample.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import (
    ConcatTrainTestParams,
    DropColsParams,
    LabelEncodeParams,
    ResampleParams,
    SplitOffUnlabelledParams,
)
from governor_ds_tools.tools.cleaning import (
    concat_train_test,
    drop_columns,
    split_off_unlabelled,
)
from governor_ds_tools.tools.feature_eng import (
    label_encode,
    resample,
)
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(**frames: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        for name, df in frames.items():
            await ledger.put(name, df)

    asyncio.run(_put())
    return ledger


def _run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def _get(ledger: StateLedger, key: str) -> Any:  # Any: ledger values are untyped
    return asyncio.run(ledger.get(key))


# ---------------------------------------------------------------------------
# concat_train_test: happy path.
# ---------------------------------------------------------------------------


def test_concat_unifies_frames_and_marks_split() -> None:
    train = pd.DataFrame(
        {
            "Driver": ["A", "B", "A"],
            "TyreLife": [3.0, 5.0, 7.0],
            "PitNextLap": [0, 1, 0],
        }
    )
    test = pd.DataFrame(
        {
            "Driver": ["C", "A"],
            "TyreLife": [4.0, 6.0],
        }
    )
    ledger = _ledger_with(dataset=train, test=test)

    result = _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="PitNextLap",
            ),
        ),
    )

    msg = result.message or ""
    assert "Concatenated" in msg
    unified = _get(ledger, "dataset")
    assert len(unified) == 5
    assert set(unified.columns) == {
        "Driver",
        "TyreLife",
        "PitNextLap",
        "_split",
        "_row_uid",
    }
    assert (unified["_split"] == "train").sum() == 3
    assert (unified["_split"] == "test").sum() == 2
    # Test-half rows have NaN target.
    test_part = unified[unified["_split"] == "test"]
    assert test_part["PitNextLap"].isna().all()
    # Train-half rows preserve the integer-coded target. concat_train_test
    # auto-promotes int → Int64 so NaN survives the dtype.
    train_part = unified[unified["_split"] == "train"]
    assert train_part["PitNextLap"].tolist() == [0, 1, 0]
    assert str(unified["PitNextLap"].dtype) == "Int64"


def test_concat_preserves_float_target_as_float() -> None:
    # Non-integer-coded targets stay as float (regression case).
    train = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y": [1.5, 2.7, 3.1],  # float target, not integer-valued
        }
    )
    test = pd.DataFrame({"x": [4.0, 5.0]})
    ledger = _ledger_with(dataset=train, test=test)
    _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="y",
            ),
        )
    )
    unified = _get(ledger, "dataset")
    assert pd.api.types.is_float_dtype(unified["y"])


# ---------------------------------------------------------------------------
# concat_train_test: error paths.
# ---------------------------------------------------------------------------


def test_concat_rejects_schema_mismatch() -> None:
    train = pd.DataFrame({"a": [1, 2], "b": [3, 4], "y": [0, 1]})
    test = pd.DataFrame({"a": [1, 2], "extra_col": [10, 20]})  # missing 'b'
    ledger = _ledger_with(dataset=train, test=test)

    result = _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="y",
            ),
        )
    )
    msg = result.message or ""
    assert "feature column mismatch" in msg
    assert "extras" in msg


def test_concat_rejects_missing_test_key() -> None:
    train = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    ledger = _ledger_with(dataset=train)

    result = _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="y",
            ),
        )
    )
    msg = result.message or ""
    assert "test dataset 'test' not found" in msg
    assert "--ignore-files" in msg  # mentions the operator workaround


def test_concat_rejects_existing_split_column() -> None:
    train = pd.DataFrame({"a": [1, 2], "y": [0, 1], "_split": ["x", "x"]})
    test = pd.DataFrame({"a": [3]})
    ledger = _ledger_with(dataset=train, test=test)

    result = _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="y",
            ),
        )
    )
    assert "reserved" in (result.message or "")


def test_concat_rejects_missing_target_col() -> None:
    train = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    test = pd.DataFrame({"a": [3]})
    ledger = _ledger_with(dataset=train, test=test)

    result = _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="missing",
            ),
        )
    )
    assert "target_col 'missing' not found" in (result.message or "")


# ---------------------------------------------------------------------------
# split_off_unlabelled.
# ---------------------------------------------------------------------------


def test_split_off_round_trips_with_engineered_columns_preserved() -> None:
    train = pd.DataFrame(
        {
            "Driver": ["A", "B", "A"],
            "TyreLife": [3.0, 5.0, 7.0],
            "PitNextLap": [0, 1, 0],
        }
    )
    test = pd.DataFrame(
        {
            "Driver": ["C", "A"],
            "TyreLife": [4.0, 6.0],
        }
    )
    ledger = _ledger_with(dataset=train, test=test)
    _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="PitNextLap",
            ),
        )
    )

    # Simulate an FE step on the unified frame that adds an engineered
    # column. The column should land on BOTH halves and survive split_off.
    unified = _get(ledger, "dataset")
    unified["TyreLife_doubled"] = unified["TyreLife"] * 2
    asyncio.run(ledger.put("dataset", unified))

    result = _run(
        split_off_unlabelled(
            ledger,
            SplitOffUnlabelledParams(dataset="dataset"),
        )
    )
    assert "Split" in (result.message or "")

    final_train = _get(ledger, "dataset")
    final_test = _get(ledger, "unlabelled_test")
    assert "_split" not in final_train.columns
    assert "_split" not in final_test.columns
    assert "TyreLife_doubled" in final_train.columns
    assert "TyreLife_doubled" in final_test.columns
    assert len(final_train) == 3
    assert len(final_test) == 2
    # Engineered values applied across both halves.
    assert final_train["TyreLife_doubled"].tolist() == [6.0, 10.0, 14.0]
    assert final_test["TyreLife_doubled"].tolist() == [8.0, 12.0]


def test_split_off_refuses_when_no_split_column() -> None:
    df = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    ledger = _ledger_with(dataset=df)
    result = _run(
        split_off_unlabelled(
            ledger,
            SplitOffUnlabelledParams(dataset="dataset"),
        )
    )
    assert "no '_split' column" in (result.message or "")


# ---------------------------------------------------------------------------
# Anti-pattern proof: label_encode on the unified frame produces
# CONSISTENT integer mappings across train and test (the s6e5 bug).
# ---------------------------------------------------------------------------


def test_label_encode_on_unified_frame_is_consistent_across_halves() -> None:
    # Setup mirrors the s6e5 bug: train has drivers {A, B}, test has
    # {B, C}. Encoded separately, "B" gets a different int in each.
    # Encoded once on the unified frame, "B" gets one int, end-to-end.
    train = pd.DataFrame(
        {
            "Driver": ["A", "B", "A", "B"],
            "PitNextLap": [0, 1, 0, 1],
        }
    )
    test = pd.DataFrame({"Driver": ["B", "C"]})
    ledger = _ledger_with(dataset=train, test=test)

    _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="PitNextLap",
            ),
        )
    )
    _run(
        label_encode(
            ledger,
            LabelEncodeParams(
                dataset="dataset",
                column="Driver",
            ),
        )
    )
    _run(
        split_off_unlabelled(
            ledger,
            SplitOffUnlabelledParams(dataset="dataset"),
        )
    )

    final_train = _get(ledger, "dataset")
    final_test = _get(ledger, "unlabelled_test")
    # "B" must have the same integer in both halves.
    b_train_values = final_train.loc[final_train.index[[1, 3]], "Driver"].unique()
    b_test_values = final_test.loc[final_test.index[[0]], "Driver"].unique()
    assert set(b_train_values) == set(b_test_values), (
        f"label_encode produced inconsistent integer for 'B': "
        f"train={b_train_values}, test={b_test_values}"
    )


# ---------------------------------------------------------------------------
# Resample guard: refuses to operate on a frame that still has _split.
# ---------------------------------------------------------------------------


def test_resample_refuses_when_split_column_present() -> None:
    # Build a unified frame; do NOT call split_off_unlabelled. Resample
    # must refuse with a message that names the fix.
    rng = np.random.default_rng(0)
    train = pd.DataFrame(
        {
            "x1": rng.normal(size=200),
            "x2": rng.normal(size=200),
            # 50/50 class balance so the stratified split is trivially fine
            # if (counterfactually) the guard didn't fire.
            "y": [0, 1] * 100,
        }
    )
    test = pd.DataFrame(
        {
            "x1": rng.normal(size=50),
            "x2": rng.normal(size=50),
        }
    )
    ledger = _ledger_with(dataset=train, test=test)
    _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="y",
            ),
        )
    )

    result = _run(
        resample(
            ledger,
            ResampleParams(
                dataset="dataset",
                target_col="y",
                method="random_oversample",
            ),
        )
    )
    msg = result.message or ""
    assert "'_split' marker column" in msg
    assert "split_off_unlabelled" in msg


# ---------------------------------------------------------------------------
# drop_columns guard: refuses to delete the reserved _split marker, which
# otherwise breaks split_off_unlabelled and causes "Input y contains NaN"
# at fit time (the s6e5 2026-05-29 run dropped _split at L39 → 5 NaN fits).
# ---------------------------------------------------------------------------


def test_drop_columns_refuses_to_drop_split_marker() -> None:
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0], "PitNextLap": [0, 1, 0]})
    test = pd.DataFrame({"x": [4.0, 5.0]})
    ledger = _ledger_with(dataset=train, test=test)
    _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="PitNextLap",
            ),
        )
    )

    result = _run(
        drop_columns(
            ledger,
            DropColsParams(dataset="dataset", columns=["_split"]),
        )
    )
    msg = result.message or ""
    assert msg.startswith("Error:")
    assert "_split" in msg
    assert "split_off_unlabelled" in msg
    # The marker must still be present, the drop was refused, not partial.
    assert "_split" in _get(ledger, "dataset").columns


def test_drop_columns_refuses_when_split_mixed_with_other_columns() -> None:
    # Even if _split is one of several requested drops, refuse the whole
    # call rather than silently dropping the others (atomic guard).
    train = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0], "junk": [9, 9, 9], "PitNextLap": [0, 1, 0]},
    )
    test = pd.DataFrame({"x": [4.0, 5.0], "junk": [9, 9]})
    ledger = _ledger_with(dataset=train, test=test)
    _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="PitNextLap",
            ),
        )
    )

    result = _run(
        drop_columns(
            ledger,
            DropColsParams(dataset="dataset", columns=["junk", "_split"]),
        )
    )
    assert (result.message or "").startswith("Error:")
    cols = _get(ledger, "dataset").columns
    assert "_split" in cols
    assert "junk" in cols  # untouched, the whole call was refused
