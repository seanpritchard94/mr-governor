"""Tests for ``diagnose_train_test_split``.

Motivated by the s6e5 pit-stop competition (plateau at LB 0.949): the
discussion board surfaced that the train/test split was stratified-
random WITHIN (Driver, Race, Year), not held-out BY that key. The
two regimes need opposite group-key strategies in FeatureEngineering,
so identifying which one applies is high-value EDA. This tool
formalizes that diagnosis.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import DiagnoseTrainTestSplitParams
from governor_ds_tools.tools.eda import diagnose_train_test_split
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(**frames: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        for name, df in frames.items():
            await ledger.put(name, df)

    asyncio.run(_put())
    return ledger


def _run(ledger: StateLedger, **params: object) -> str:
    result = asyncio.run(
        diagnose_train_test_split(
            ledger,
            DiagnoseTrainTestSplitParams(**params),
        ),
    )
    return result.message or ""


def _get_artifact(ledger: StateLedger, key: str) -> dict[str, Any]:
    return asyncio.run(ledger.get(key))


# ---------------------------------------------------------------------------
# STRATIFIED-RANDOM regime (the s6e5 case).
# ---------------------------------------------------------------------------


def test_stratified_random_within_nested_key_recommends_finest_key() -> None:
    # Five drivers × three races × four stints × ~6 laps each = 360 rows.
    # Split half train / half test by alternating row index within each
    # (Driver, Race, Year, Stint), exactly s6e5's structure: every test
    # row has sibling train rows in the same finest unit.
    rng = np.random.default_rng(0)
    rows = []
    for driver in ["A", "B", "C", "D", "E"]:
        for race in ["R1", "R2", "R3"]:
            for stint in range(1, 5):
                for lap in range(6):
                    rows.append(
                        {
                            "Driver": driver,
                            "Race": race,
                            "Year": 2024,
                            "Stint": stint,
                            "LapNumber": lap,
                            "TyreLife": float(lap + rng.normal(0, 0.1)),
                        }
                    )
    df = pd.DataFrame(rows)
    df["_rid"] = np.arange(len(df))
    train = df[df["_rid"] % 2 == 0].drop(columns=["_rid"]).reset_index(drop=True)
    test = df[df["_rid"] % 2 == 1].drop(columns=["_rid"]).reset_index(drop=True)

    ledger = _ledger_with(dataset=train, test=test)
    msg = _run(ledger, train="dataset", test="test")

    assert "STRATIFIED-RANDOM" in msg
    artifact = _get_artifact(ledger, "dataset_test_split_diagnostic")
    assert artifact["verdict"] == "STRATIFIED-RANDOM"
    # The finest recommended key should include Stint (and Driver/Race/Year
    # are folded in via the cumulative candidate-key construction).
    finest = artifact["recommended_group_keys"][0]
    assert "Stint" in finest, f"finest recommended key missing Stint: {finest}"
    # Every recommended key's rows_share is above the default threshold.
    for entry in artifact["candidate_keys"]:
        if entry["key"] in artifact["recommended_group_keys"]:
            assert entry["rows_share"] >= 0.80


# ---------------------------------------------------------------------------
# GROUPED regime (held-out entity).
# ---------------------------------------------------------------------------


def test_grouped_by_entity_reports_grouped_verdict() -> None:
    # Three drivers in train; three DIFFERENT drivers in test. No overlap.
    train = pd.DataFrame(
        {
            "Driver": ["A", "A", "B", "B", "C", "C"] * 3,
            "Race": ["R1"] * 18,
            "Year": [2024] * 18,
            "value": list(range(18)),
        }
    )
    test = pd.DataFrame(
        {
            "Driver": ["X", "X", "Y", "Y", "Z", "Z"] * 2,
            "Race": ["R1"] * 12,
            "Year": [2024] * 12,
            "value": list(range(12)),
        }
    )

    ledger = _ledger_with(dataset=train, test=test)
    msg = _run(
        ledger,
        train="dataset",
        test="test",
        candidate_group_keys=[["Driver"], ["Driver", "Race"]],
    )

    assert "GROUPED" in msg
    artifact = _get_artifact(ledger, "dataset_test_split_diagnostic")
    assert artifact["verdict"] == "GROUPED"
    # No safe finer keys recommended; the verdict text steers callers
    # to coarser attribute-based encodings.
    assert artifact["recommended_group_keys"] == []
    assert "NaN on test" in msg


# ---------------------------------------------------------------------------
# Edge cases.
# ---------------------------------------------------------------------------


def test_missing_test_dataset_returns_helpful_error() -> None:
    train = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    ledger = _ledger_with(dataset=train)
    msg = _run(ledger, train="dataset", test="test")
    # Helpful error names the missing dataset AND the operator workaround.
    assert "test dataset 'test' not found" in msg
    assert "--ignore-files" in msg


def test_unclear_verdict_when_overlap_is_partial() -> None:
    # Half-overlap regime: train + test share half their (Driver, Year)
    # pairs, but each unique pair appears in only one frame.
    train = pd.DataFrame(
        {
            "Driver": ["A", "A", "B", "B", "C", "C", "D", "D"],
            "Year": [2024] * 8,
            "value": list(range(8)),
        }
    )
    test = pd.DataFrame(
        {
            "Driver": ["A", "B", "E", "F"],
            "Year": [2024] * 4,
            "value": list(range(4)),
        }
    )

    ledger = _ledger_with(dataset=train, test=test)
    msg = _run(
        ledger,
        train="dataset",
        test="test",
        candidate_group_keys=[["Driver"]],
        min_overlap_for_stratified=0.80,
    )

    # Two of four test drivers in train → rows_share = 0.50, which
    # is below the 0.80 threshold but above the 0.05 GROUPED floor.
    artifact = _get_artifact(ledger, "dataset_test_split_diagnostic")
    assert artifact["verdict"] == "UNCLEAR"
    assert "Mixed signal" in msg


def test_skipped_keys_listed_when_column_missing() -> None:
    train = pd.DataFrame(
        {
            "Driver": ["A", "B"] * 6,
            "Stint": [1, 2] * 6,
            "value": list(range(12)),
        }
    )
    test = pd.DataFrame(
        {
            # Test set lacks the Stint column, that candidate key must be
            # reported as skipped rather than crashing the tool.
            "Driver": ["A", "B"] * 3,
            "value": list(range(6)),
        }
    )

    ledger = _ledger_with(dataset=train, test=test)
    msg = _run(
        ledger,
        train="dataset",
        test="test",
        candidate_group_keys=[["Driver"], ["Driver", "Stint"]],
    )

    assert "Skipped" in msg or "skipped" in msg
    assert "Stint" in msg


def test_empty_frames_rejected() -> None:
    train = pd.DataFrame({"a": [1], "b": [2]}).iloc[0:0]
    test = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    ledger = _ledger_with(dataset=train, test=test)
    msg = _run(ledger, train="dataset", test="test")
    assert "non-empty" in msg


def test_category_dtype_does_not_inflate_overlap_with_phantom_levels() -> None:
    # Both frames share the same category dtype with levels [A, B, C, D]
    # but train only observes A, B and test only observes C, D. With
    # observed=False (a bug), groupby would include 0-size phantom rows
    # for the unobserved levels, making the intersection count 4 groups
    # of "shared" data that don't actually exist. observed=True correctly
    # reports 0 shared groups and a GROUPED verdict.
    levels = pd.CategoricalDtype(categories=["A", "B", "C", "D"], ordered=False)
    train = pd.DataFrame(
        {
            "Driver": pd.Series(["A", "A", "B", "B"] * 3, dtype=levels),
            "value": list(range(12)),
        }
    )
    test = pd.DataFrame(
        {
            "Driver": pd.Series(["C", "D"] * 3, dtype=levels),
            "value": list(range(6)),
        }
    )

    ledger = _ledger_with(dataset=train, test=test)
    _run(
        ledger,
        train="dataset",
        test="test",
        candidate_group_keys=[["Driver"]],
    )
    artifact = _get_artifact(ledger, "dataset_test_split_diagnostic")
    driver_entry = next(o for o in artifact["candidate_keys"] if o["key"] == ["Driver"])
    assert driver_entry["shared_groups"] == 0, (
        f"phantom-level inflation: {driver_entry['shared_groups']} shared groups "
        f"reported even though train levels {{A,B}} and test levels {{C,D}} don't overlap"
    )
    assert driver_entry["rows_share"] == 0.0
    assert artifact["verdict"] == "GROUPED"
