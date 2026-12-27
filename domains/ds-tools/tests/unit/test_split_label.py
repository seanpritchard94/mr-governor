"""Tests for ``format_split_note`` and the ``cached_is_resampled`` field.

The 2026-05-27-01:35 F1 run agent read ``"reused resample'd split"`` in
a fit_* result and assumed the live training data was a resample output
,  but the cached split had actually been written by a prior fit_* on a
fresh non-resampled 80/20. The misleading label likely contributed to
the agent not retrying ``stack_models`` after a recoverable schema-
mismatch error: if it thought resample was still live, the L1 guard
would be expected to refuse the retry anyway.

The fix differentiates the "reused" label based on whether the
``_config_resampled`` flag is still set when the split is loaded. The
``TrainTestSplit.cached_is_resampled`` field carries this state and
``format_split_note`` renders accordingly.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.tools._helpers import (
    TrainTestSplit,
    format_split_note,
    load_or_split_train_test,
)
from governor_mcp_kit.ledger import StateLedger


def _make_split(
    *,
    train_rows: int,
    test_rows: int,
    split_status: str,
    cached_is_resampled: bool,
) -> TrainTestSplit:
    """Build a minimal TrainTestSplit shaped only for format_split_note."""
    return TrainTestSplit(
        x_train=pd.DataFrame({"a": range(train_rows)}),
        x_test=pd.DataFrame({"a": range(test_rows)}),
        y_train=pd.Series([0] * train_rows),
        y_test=pd.Series([0] * test_rows),
        has_cat=False,
        encoder=None,
        reused_split=split_status == "reused",
        split_status=split_status,
        cached_is_resampled=cached_is_resampled,
    )


class TestFormatSplitNote:
    """Pure-function tests for the label rendering."""

    def test_reused_with_resample_live_says_resampled(self) -> None:
        """When the cached split actually came from resample, the
        label must surface that, agents rely on this signal."""
        split = _make_split(
            train_rows=562_814,
            test_rows=87_828,
            split_status="reused",
            cached_is_resampled=True,
        )
        note = format_split_note(split)
        assert "reused resample'd split" in note
        assert "not resampled" not in note
        assert "562,814" in note
        assert "87,828" in note

    def test_reused_without_resample_says_not_resampled(self) -> None:
        """The key fix: when train_data is just a cached fresh split
        (prior fit_* writeback), the label must NOT claim it's
        resampled. This is what the agent was misreading."""
        split = _make_split(
            train_rows=351_312,
            test_rows=87_828,
            split_status="reused",
            cached_is_resampled=False,
        )
        note = format_split_note(split)
        assert "reused cached split (not resampled)" in note
        # And crucially does NOT contain the old misleading label
        # without the qualifier.
        assert "resample'd split" not in note

    def test_fresh_stale_unchanged(self) -> None:
        """The fresh-stale branch (column drift) is unaffected by this
        change, its warning still surfaces."""
        split = _make_split(
            train_rows=351_312,
            test_rows=87_828,
            split_status="fresh_stale",
            cached_is_resampled=False,
        )
        note = format_split_note(split)
        assert "fresh 80/20 split" in note
        assert "WARNING" in note
        assert "stale" in note

    def test_fresh_no_prior_unchanged(self) -> None:
        """The fresh-no-prior branch (no cached split at all) is also
        unaffected. Sanity check."""
        split = _make_split(
            train_rows=351_312,
            test_rows=87_828,
            split_status="fresh_no_prior",
            cached_is_resampled=False,
        )
        note = format_split_note(split)
        assert "no pre-existing resample split" in note


class TestCachedIsResampledFieldPopulation:
    """End-to-end: ``load_or_split_train_test`` must correctly set
    ``cached_is_resampled`` based on the live ``_config_resampled``
    flag at return time (after Fix D's potential clearer has run)."""

    def test_field_is_true_when_resample_live_and_reused(self) -> None:
        async def _run() -> bool:
            ledger = StateLedger()
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            # Cached split column-matches dataset → reused.
            await ledger.put(
                "train_data",
                pd.DataFrame(
                    {
                        "a": range(160),
                        "b": range(160, 320),  # oversampled
                        "target": [0, 1] * 80,
                    }
                ),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(20),
                        "b": range(20, 40),
                        "target": [0, 1] * 10,
                    }
                ),
            )
            await ledger.put(
                "_config_resampled",
                {
                    "method": "random_oversample",
                    "source_dataset": "dataset",
                    "train_rows_after": 160,
                },
            )
            split = await load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="test",
            )
            return split.cached_is_resampled

        assert asyncio.run(_run()) is True

    def test_field_is_false_when_flag_was_cleared_by_fix_d(self) -> None:
        """The Fix D path: stale train_data triggers a fresh split AND
        clears _config_resampled. The returned split's flag should
        reflect the post-clear state (False)."""

        async def _run() -> bool:
            ledger = StateLedger()
            # Three-column dataset; train_data only has two → drift.
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "c": range(200, 300),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            await ledger.put(
                "train_data",
                pd.DataFrame(
                    {
                        "a": range(80),
                        "b": range(80, 160),
                        "target": [0, 1] * 40,
                    }
                ),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(20),
                        "b": range(20, 40),
                        "target": [0, 1] * 10,
                    }
                ),
            )
            await ledger.put(
                "_config_resampled",
                {
                    "method": "random_oversample",
                    "source_dataset": "dataset",
                    "train_rows_after": 80,
                },
            )
            split = await load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="test",
            )
            return split.cached_is_resampled

        assert asyncio.run(_run()) is False

    def test_field_is_false_when_no_resample_flag_exists(self) -> None:
        """No resample was ever called this workflow. The field defaults
        to False regardless of split_status."""

        async def _run() -> bool:
            ledger = StateLedger()
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            split = await load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="test",
            )
            return split.cached_is_resampled

        assert asyncio.run(_run()) is False


@dataclass
class _StubSplit:
    """Defensive: format_split_note shouldn't crash on a TrainTestSplit
    constructed without the new field (older test fixtures)."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    split_status: str
    cached_is_resampled: bool = False


class TestBackwardCompatibility:
    def test_default_cached_is_resampled_is_false(self) -> None:
        """Existing TrainTestSplit consumers that don't set the new
        field default to False, which renders as the new
        not-resampled label rather than blowing up. This protects
        every test fixture that constructs TrainTestSplit manually."""
        split = TrainTestSplit(
            x_train=pd.DataFrame({"a": [1, 2, 3]}),
            x_test=pd.DataFrame({"a": [4]}),
            y_train=pd.Series([0, 1, 0]),
            y_test=pd.Series([1]),
            has_cat=False,
            encoder=None,
            reused_split=True,
            split_status="reused",
            # cached_is_resampled omitted, should default to False
        )
        assert split.cached_is_resampled is False
        note = format_split_note(split)
        assert "not resampled" in note


class TestNanTargetPreflight:
    """``load_or_split_train_test`` must refuse a NaN-labelled target with
    an actionable message instead of letting scikit-learn raise the opaque
    "Input y contains NaN" deep inside .fit().

    Regression for the s6e5 2026-05-29 run, where the combined train+test
    transductive frame (holdout half has target=NaN) was fed to fit_* ten
    separate times, each dying on the unhelpful sklearn error.
    """

    def test_fresh_split_path_rejects_nan_target_with_actionable_message(
        self,
    ) -> None:
        async def _run() -> None:
            ledger = StateLedger()
            # 6 labelled rows + 4 holdout rows with NaN target, the shape
            # concat_train_test produces before split_off_unlabelled.
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(10),
                        "b": range(10, 20),
                        "target": [0, 1, 0, 1, 0, 1, np.nan, np.nan, np.nan, np.nan],
                    }
                ),
            )
            await load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="fit_lightgbm",
            )

        with pytest.raises(ValueError, match="contains 4 NaN label") as exc:
            asyncio.run(_run())
        msg = str(exc.value)
        assert "split_off_unlabelled" in msg
        assert "fit_lightgbm" in msg

    def test_reused_split_path_rejects_nan_target(self) -> None:
        async def _run() -> None:
            ledger = StateLedger()
            # dataset + a column-matching cached split whose train_data
            # target carries NaN (e.g. a botched cached split).
            base_cols = {"a": range(6), "b": range(6, 12)}
            await ledger.put(
                "dataset",
                pd.DataFrame({**base_cols, "target": [0, 1, 0, 1, 0, 1]}),
            )
            await ledger.put(
                "train_data",
                pd.DataFrame({**base_cols, "target": [0, 1, np.nan, 1, 0, 1]}),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(2),
                        "b": range(2, 4),
                        "target": [0, 1],
                    }
                ),
            )
            await load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="fit_catboost",
            )

        with pytest.raises(ValueError, match="NaN label"):
            asyncio.run(_run())

    def test_clean_target_passes_through(self) -> None:
        """No NaN in the target → the guard is a no-op and the split is
        produced normally."""

        async def _run() -> TrainTestSplit:
            ledger = StateLedger()
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(20),
                        "b": range(20, 40),
                        "target": [0, 1] * 10,
                    }
                ),
            )
            return await load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="fit_lightgbm",
            )

        split = asyncio.run(_run())
        assert split.y_train.isna().sum() == 0
        assert split.y_test.isna().sum() == 0
