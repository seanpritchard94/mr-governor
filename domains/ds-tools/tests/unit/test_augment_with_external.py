"""Tests for ``augment_with_external`` / ``build_augmented_split`` and the
leakage guard that keeps external rows out of a naive eval holdout.

Row-augmentation adds extra *labelled* training examples from a related
source (the original real-world dataset a synthetic competition was
derived from). The contract: external rows enrich training and flow
through FE with the competition rows, but the evaluation holdout is
drawn from competition rows only so the held-out score stays on the
deployment distribution.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import (
    AugmentWithExternalParams,
    BuildAugmentedSplitParams,
    ConcatTrainTestParams,
    SplitOffUnlabelledParams,
)
from governor_ds_tools.tools._helpers import load_or_split_train_test
from governor_ds_tools.tools.cleaning import (
    _AUGMENT_INDICATOR_COLUMN,
    _AUGMENT_SPLIT_VALUE,
    _SPLIT_MARKER_COLUMN,
    augment_with_external,
    concat_train_test,
    split_off_unlabelled,
)
from governor_ds_tools.tools.feature_eng import build_augmented_split
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(**frames: object) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        for name, value in frames.items():
            await ledger.put(name, value)

    asyncio.run(_put())
    return ledger


def _run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def _get(ledger: StateLedger, key: str) -> Any:  # Any: ledger values are untyped
    return asyncio.run(ledger.get(key))


def _competition(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "Driver": rng.choice(["A", "B", "C"], size=n),
            "TyreLife": rng.integers(1, 30, size=n).astype(float),
            "PitNextLap": rng.integers(0, 2, size=n),
        }
    )


def _external(n: int = 40, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # No `id` column (primary-only); an extra Normalized column the
    # primary lacks (external-only, should be dropped).
    return pd.DataFrame(
        {
            "Driver": rng.choice(["A", "B", "C"], size=n),
            "TyreLife": rng.integers(1, 30, size=n).astype(float),
            "Normalized_TyreLife": rng.random(size=n),
            "PitNextLap": rng.integers(0, 2, size=n),
        }
    )


# ---------------------------------------------------------------------------
# augment_with_external
# ---------------------------------------------------------------------------


def test_augment_appends_rows_and_marks_split() -> None:
    ledger = _ledger_with(dataset=_competition(60), ext=_external(40))
    result = _run(
        augment_with_external(
            ledger,
            AugmentWithExternalParams(
                dataset="dataset",
                external="ext",
                target_col="PitNextLap",
            ),
        ),
    )
    assert "Error" not in result.message
    out = _get(ledger, "dataset")
    assert len(out) == 100
    vals = set(out[_SPLIT_MARKER_COLUMN].unique())
    assert vals == {"train", _AUGMENT_SPLIT_VALUE}
    assert (out[_SPLIT_MARKER_COLUMN] == _AUGMENT_SPLIT_VALUE).sum() == 40
    # Indicator added; external rows = 1, competition = 0.
    assert _AUGMENT_INDICATOR_COLUMN in out.columns
    aug = out[_SPLIT_MARKER_COLUMN] == _AUGMENT_SPLIT_VALUE
    assert (out.loc[aug, _AUGMENT_INDICATOR_COLUMN] == 1).all()
    assert (out.loc[~aug, _AUGMENT_INDICATOR_COLUMN] == 0).all()


def test_augment_harmonizes_columns() -> None:
    ledger = _ledger_with(dataset=_competition(60), ext=_external(40))
    _run(
        augment_with_external(
            ledger,
            AugmentWithExternalParams(
                dataset="dataset",
                external="ext",
                target_col="PitNextLap",
            ),
        ),
    )
    out = _get(ledger, "dataset")
    # external-only column dropped; primary-only 'id' present but NaN on
    # external rows.
    assert "Normalized_TyreLife" not in out.columns
    assert "id" in out.columns
    aug = out[_SPLIT_MARKER_COLUMN] == _AUGMENT_SPLIT_VALUE
    assert out.loc[aug, "id"].isna().all()
    assert out.loc[~aug, "id"].notna().all()


def test_augment_no_indicator_when_disabled() -> None:
    ledger = _ledger_with(dataset=_competition(60), ext=_external(40))
    _run(
        augment_with_external(
            ledger,
            AugmentWithExternalParams(
                dataset="dataset",
                external="ext",
                target_col="PitNextLap",
                add_indicator=False,
            ),
        ),
    )
    out = _get(ledger, "dataset")
    assert _AUGMENT_INDICATOR_COLUMN not in out.columns


def test_augment_refuses_unlabelled_external() -> None:
    ext = _external(40).drop(columns=["PitNextLap"])
    ledger = _ledger_with(dataset=_competition(60), ext=ext)
    result = _run(
        augment_with_external(
            ledger,
            AugmentWithExternalParams(
                dataset="dataset",
                external="ext",
                target_col="PitNextLap",
            ),
        ),
    )
    assert "Error" in result.message
    assert "no 'PitNextLap'" in result.message or "no 'PitNextLap'" in result.message


def test_augment_composes_with_concat_train_test() -> None:
    train = _competition(60)
    test = _competition(20, seed=5).drop(columns=["PitNextLap"])
    ext = _external(40)
    ledger = _ledger_with(dataset=train, test=test, ext=ext)
    _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="PitNextLap",
            ),
        ),
    )
    result = _run(
        augment_with_external(
            ledger,
            AugmentWithExternalParams(
                dataset="dataset",
                external="ext",
                target_col="PitNextLap",
            ),
        ),
    )
    assert "Error" not in result.message
    out = _get(ledger, "dataset")
    assert set(out[_SPLIT_MARKER_COLUMN].unique()) == {
        "train",
        "test",
        _AUGMENT_SPLIT_VALUE,
    }


# ---------------------------------------------------------------------------
# build_augmented_split
# ---------------------------------------------------------------------------


def _augmented_dataset() -> StateLedger:
    ledger = _ledger_with(dataset=_competition(80), ext=_external(50))
    _run(
        augment_with_external(
            ledger,
            AugmentWithExternalParams(
                dataset="dataset",
                external="ext",
                target_col="PitNextLap",
            ),
        ),
    )
    return ledger


def test_build_split_holdout_is_competition_only() -> None:
    ledger = _augmented_dataset()
    result = _run(
        build_augmented_split(
            ledger,
            BuildAugmentedSplitParams(dataset="dataset", target_col="PitNextLap"),
        ),
    )
    assert "Error" not in result.message
    train_df = _get(ledger, "train_data")
    test_df = _get(ledger, "test_data")
    # No marker columns leak into the split frames.
    assert _SPLIT_MARKER_COLUMN not in train_df.columns
    assert _SPLIT_MARKER_COLUMN not in test_df.columns
    # All 50 external rows landed in train; none in holdout. External rows
    # are identifiable by the is_external indicator.
    assert int(train_df[_AUGMENT_INDICATOR_COLUMN].sum()) == 50
    assert int(test_df[_AUGMENT_INDICATOR_COLUMN].sum()) == 0
    # Holdout is 20% of the 80 competition rows.
    assert len(test_df) == 16
    # train_data = remaining competition (64) + all external (50).
    assert len(train_df) == 64 + 50
    cfg = _get(ledger, "_config_augmented")
    assert cfg["external_rows"] == 50
    assert cfg["holdout_rows"] == 16


def test_build_split_peels_unlabelled() -> None:
    train = _competition(80)
    test = _competition(20, seed=5).drop(columns=["PitNextLap"])
    ext = _external(50)
    ledger = _ledger_with(dataset=train, test=test, ext=ext)
    _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="PitNextLap",
            ),
        ),
    )
    _run(
        augment_with_external(
            ledger,
            AugmentWithExternalParams(
                dataset="dataset",
                external="ext",
                target_col="PitNextLap",
            ),
        ),
    )
    result = _run(
        build_augmented_split(
            ledger,
            BuildAugmentedSplitParams(dataset="dataset", target_col="PitNextLap"),
        ),
    )
    assert "Error" not in result.message
    unlab = _get(ledger, "unlabelled_test")
    assert len(unlab) == 20
    # Held-out competition rows never include the unlabelled rows.
    test_df = _get(ledger, "test_data")
    assert int(test_df[_AUGMENT_INDICATOR_COLUMN].sum()) == 0


def test_build_split_group_disjoint() -> None:
    ledger = _augmented_dataset()
    _run(ledger.put("_config_group_col", "Driver"))
    result = _run(
        build_augmented_split(
            ledger,
            BuildAugmentedSplitParams(dataset="dataset", target_col="PitNextLap"),
        ),
    )
    assert "Error" not in result.message
    train_df = _get(ledger, "train_data")
    test_df = _get(ledger, "test_data")
    # Holdout drivers are disjoint from the *competition* training drivers.
    comp_train_drivers = set(
        train_df.loc[train_df[_AUGMENT_INDICATOR_COLUMN] == 0, "Driver"],
    )
    holdout_drivers = set(test_df["Driver"])
    assert comp_train_drivers.isdisjoint(holdout_drivers)


def test_build_split_refuses_without_augment_rows() -> None:
    ledger = _ledger_with(dataset=_competition(40))
    result = _run(
        build_augmented_split(
            ledger,
            BuildAugmentedSplitParams(dataset="dataset", target_col="PitNextLap"),
        ),
    )
    assert "Error" in result.message
    assert "no" in result.message.lower()


# ---------------------------------------------------------------------------
# leakage guard + split_off_unlabelled redirect
# ---------------------------------------------------------------------------


def test_fresh_split_refuses_when_augment_rows_present() -> None:
    ledger = _augmented_dataset()
    with pytest.raises(ValueError, match="build_augmented_split"):
        _run(
            load_or_split_train_test(
                ledger,
                "dataset",
                "PitNextLap",
                caller="fit_lightgbm",
            ),
        )


def test_reused_split_after_build_is_leakage_free() -> None:
    ledger = _augmented_dataset()
    # Mirror a realistic post-FE frame: the raw 'Driver' object column has
    # been encoded away by the time the terminal split runs, so the staleness
    # check (filtered source feats vs unfiltered train cols) sees a match and
    # the prebuilt split is reused rather than redrawn.
    ds = _get(ledger, "dataset")
    ds["Driver"] = ds["Driver"].astype("category").cat.codes
    _run(ledger.put("dataset", ds))
    _run(
        build_augmented_split(
            ledger,
            BuildAugmentedSplitParams(dataset="dataset", target_col="PitNextLap"),
        ),
    )
    split = _run(
        load_or_split_train_test(
            ledger,
            "dataset",
            "PitNextLap",
            caller="fit_lightgbm",
        ),
    )
    assert split.reused_split is True
    # The reused holdout carries no external rows.
    assert int(split.x_test[_AUGMENT_INDICATOR_COLUMN].sum()) == 0


def test_split_off_unlabelled_redirects_on_augment_rows() -> None:
    ledger = _augmented_dataset()
    result = _run(
        split_off_unlabelled(
            ledger,
            SplitOffUnlabelledParams(dataset="dataset"),
        ),
    )
    assert "Error" in result.message
    assert "build_augmented_split" in result.message
