"""Tests for ``fit_realmlp``, ``re_concat``, and the ``add_group_stats``
transductive-mode guard relaxation.

Motivated by the 2026-05-28 s6e5 runs which showed:
- A GBM-only stack plateaus at ~0.946 ROC-AUC, agent itself flagged
  "GBMs cluster tightly … adding another GBM won't help" and needed
  RealMLP architectural diversity to escape.
- Post-`split_off_unlabelled` FE backtracks force the agent to mirror
  every formula across two frames by hand. `re_concat` lets it
  re-unify and do further transductive FE once.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Coroutine
from typing import Any

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import (
    AddGroupStatsParams,
    ConcatTrainTestParams,
    FitRealMLPParams,
    ReConcatParams,
    SplitOffUnlabelledParams,
)
from governor_ds_tools.tools.classification import fit_realmlp
from governor_ds_tools.tools.cleaning import (
    concat_train_test,
    re_concat,
    split_off_unlabelled,
)
from governor_ds_tools.tools.feature_eng import add_group_stats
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
# fit_realmlp, smoke test on a small synthetic classification dataset.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason=(
        "RealMLP's Lightning Trainer can crash in macOS libomp, which ds-tools never "
        "runs on (it runs only in a Linux container). On Linux, spike S5 found no "
        "crash (decision record 0005); this in-process fit is the check it asked "
        "CI to repeat on amd64."
    ),
)
def test_fit_realmlp_trains_and_records_metric() -> None:
    rng = np.random.default_rng(0)
    n = 800
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = ((x1 + x2 + 0.3 * x3) > 0.5).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})
    ledger = _ledger_with(dataset=df)

    result = _run(
        fit_realmlp(
            ledger,
            FitRealMLPParams(
                dataset="dataset",
                target_col="y",
                # n_epochs=1 + device=cpu + verbosity=0 keeps the test
                # fast (~1s) and deterministic; the goal is wiring
                # validation, not measuring RealMLP's accuracy.
                params={"n_epochs": 1, "device": "cpu", "verbosity": 0},
            ),
        ),
    )
    msg = result.message or ""
    assert "Trained RealMLP-TD" in msg
    assert "Stored as 'model' and 'model_realmlp'" in msg
    # Default target metric on a binary problem is accuracy unless
    # the workflow overrides, check both the message and that the
    # metric was recorded.
    assert result.metrics is not None
    assert len(result.metrics) >= 1
    model_a = _get(ledger, "model")
    model_b = _get(ledger, "model_realmlp")
    assert model_a is model_b


def test_fit_realmlp_schema_round_trips_params() -> None:
    # The wiring path: params get accepted and forwarded into the
    # RealMLP estimator construction. Doesn't actually fit anything,
    # so it sidesteps the Lightning/asyncio interaction.
    p = FitRealMLPParams(
        dataset="dataset",
        target_col="y",
        n_cv=3,
        params={"n_epochs": 1, "device": "cpu"},
    )
    assert p.dataset == "dataset"
    assert p.target_col == "y"
    assert p.n_cv == 3
    assert (p.params or {}).get("n_epochs") == 1
    assert (p.params or {}).get("device") == "cpu"


def test_fit_realmlp_rejects_regression_target() -> None:
    df = pd.DataFrame(
        {
            "x1": np.random.default_rng(0).normal(size=300),
            # Continuous target, clearly not classification.
            "y": np.random.default_rng(0).normal(size=300) * 100,
        }
    )
    ledger = _ledger_with(dataset=df)
    result = _run(
        fit_realmlp(ledger, FitRealMLPParams(dataset="dataset", target_col="y")),
    )
    assert "classification-only" in (result.message or "")


# ---------------------------------------------------------------------------
# re_concat, round-trip after split_off_unlabelled.
# ---------------------------------------------------------------------------


def test_re_concat_round_trip_after_split_off() -> None:
    # End-to-end: concat → split_off → re_concat → split_off again.
    # After all of that, dataset and unlabelled_test should match the
    # post-first-split-off state on row counts and columns.
    train = pd.DataFrame(
        {
            "Driver": ["A", "B", "A", "B"],
            "TyreLife": [3.0, 5.0, 7.0, 9.0],
            "PitNextLap": [0, 1, 0, 1],
        }
    )
    test = pd.DataFrame(
        {
            "Driver": ["A", "B"],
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
    _run(
        split_off_unlabelled(
            ledger,
            SplitOffUnlabelledParams(dataset="dataset"),
        )
    )
    after_first_split = _get(ledger, "dataset").copy()
    after_first_holdout = _get(ledger, "unlabelled_test").copy()

    result = _run(re_concat(ledger, ReConcatParams(target_col="PitNextLap")))
    msg = result.message or ""
    assert "Re-unified" in msg, f"expected re-unify language, got: {msg}"
    unified = _get(ledger, "dataset")
    assert "_split" in unified.columns
    assert len(unified) == len(after_first_split) + len(after_first_holdout)

    # Split off again, should restore exactly the prior partition.
    _run(
        split_off_unlabelled(
            ledger,
            SplitOffUnlabelledParams(dataset="dataset"),
        )
    )
    re_split_train = _get(ledger, "dataset")
    re_split_holdout = _get(ledger, "unlabelled_test")
    assert len(re_split_train) == len(after_first_split)
    assert len(re_split_holdout) == len(after_first_holdout)
    assert set(re_split_train.columns) == set(after_first_split.columns)


def test_re_concat_refuses_when_schemas_drift() -> None:
    # After split_off, the agent adds a new column to `dataset` only.
    # re_concat must refuse (delegating through concat_train_test's
    # schema check) and tell the caller what went wrong.
    train = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y": [0, 1, 0],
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
    _run(split_off_unlabelled(ledger, SplitOffUnlabelledParams(dataset="dataset")))

    # Drift: add a column to labelled only.
    labelled = _get(ledger, "dataset").copy()
    labelled["new_col"] = 42.0
    asyncio.run(ledger.put("dataset", labelled))

    result = _run(re_concat(ledger, ReConcatParams(target_col="y")))
    msg = result.message or ""
    assert "feature column mismatch" in msg, f"expected schema-mismatch refusal, got: {msg}"
    assert "new_col" in msg


def test_re_concat_does_not_corrupt_unlabelled_on_schema_drift_refusal() -> None:
    # Regression: an earlier version of re_concat stripped the target
    # column from unlabelled_test BEFORE delegating to concat_train_test.
    # If the delegate then refused (e.g. schema drift on the labelled
    # side), unlabelled_test was permanently missing its target column.
    # The fix uses a staged temp key for the strip, leaving the original
    # unlabelled frame intact when the delegate refuses.
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [0, 1, 0]})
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
    _run(split_off_unlabelled(ledger, SplitOffUnlabelledParams(dataset="dataset")))

    # Snapshot the unlabelled frame as it exists after split_off.
    unlabelled_before = _get(ledger, "unlabelled_test").copy()

    # Drift the labelled frame so re_concat will refuse.
    labelled = _get(ledger, "dataset").copy()
    labelled["new_col"] = 7.0
    asyncio.run(ledger.put("dataset", labelled))

    result = _run(re_concat(ledger, ReConcatParams(target_col="y")))
    assert "Error" in (result.message or "")

    # unlabelled_test must be byte-for-byte unchanged from the snapshot.
    unlabelled_after = _get(ledger, "unlabelled_test")
    pd.testing.assert_frame_equal(unlabelled_before, unlabelled_after)
    # The internal staged key must not leak into the user-visible error.
    assert "__re_concat_staged" not in (result.message or "")


def test_re_concat_helpful_error_when_unlabelled_missing() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0], "y": [0, 1]})
    ledger = _ledger_with(dataset=df)
    result = _run(re_concat(ledger, ReConcatParams(target_col="y")))
    msg = result.message or ""
    assert "'unlabelled_test' not found" in msg
    # The message should hint at the right tool for first-time concat.
    assert "concat_train_test" in msg


# ---------------------------------------------------------------------------
# add_group_stats guard relaxation: should bypass when in transductive mode.
# ---------------------------------------------------------------------------


def test_add_group_stats_bypasses_leak_guard_in_transductive_mode() -> None:
    # Simulate the s6e5 backtrack scenario: train_data exists in the
    # ledger (from a prior fit), dataset is in transductive mode
    # (has _split marker), agent re-runs add_group_stats expecting it
    # to work. Without the guard relaxation this refuses; with it,
    # group stats are computed using both train+test rows.
    train = pd.DataFrame(
        {
            "Driver": ["A", "A", "B", "B"],
            "TyreLife": [3.0, 5.0, 4.0, 6.0],
            "y": [0, 1, 0, 1],
        }
    )
    test = pd.DataFrame(
        {
            "Driver": ["A", "B"],
            "TyreLife": [7.0, 8.0],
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

    # Plant a non-empty train_data so the existing guard would trigger.
    asyncio.run(ledger.put("train_data", train.copy()))

    result = _run(
        add_group_stats(
            ledger,
            AddGroupStatsParams(
                dataset="dataset",
                group_cols=["Driver"],
                value_cols=["TyreLife"],
                aggs=["mean", "max"],
            ),
        )
    )
    msg = result.message or ""
    # Bypass means the call succeeds rather than returning the refusal.
    assert "Error" not in msg, f"expected bypass under transductive mode, got: {msg}"
    assert "Added" in msg or "group" in msg.lower()

    unified = _get(ledger, "dataset")
    # The mean for Driver A should include all four A-rows (train+test):
    # mean(3, 5, 7) = 5.0. (Driver A in train: rows 0,1 with vals 3,5;
    # in test: row 4 with val 7.)
    a_rows = unified[unified["Driver"] == "A"]
    expected_a_mean = 5.0
    actual_a_mean = a_rows["grp_TyreLife__Driver_mean"].iloc[0]
    assert abs(actual_a_mean - expected_a_mean) < 1e-9, (
        f"transductive group mean should include both train+test rows: "
        f"got {actual_a_mean}, expected {expected_a_mean}"
    )


def test_add_group_stats_still_refuses_when_split_committed_outside_transductive_mode() -> None:
    # Regression: the guard relaxation must NOT weaken protection for
    # the legitimate case it was guarding against, dataset has no
    # `_split` marker (no concat_train_test ran) but train_data exists
    # (a real resample committed). Refusal must still fire.
    df = pd.DataFrame(
        {
            "Driver": ["A", "A", "B", "B"] * 5,
            "TyreLife": list(range(20)),
            "y": [0, 1] * 10,
        }
    )
    ledger = _ledger_with(dataset=df)
    asyncio.run(ledger.put("train_data", df.iloc[:16].copy()))

    result = _run(
        add_group_stats(
            ledger,
            AddGroupStatsParams(
                dataset="dataset",
                group_cols=["Driver"],
                value_cols=["TyreLife"],
                aggs=["mean"],
            ),
        )
    )
    msg = result.message or ""
    assert "refused" in msg, f"guard should still fire outside transductive mode: {msg}"
    assert "train_data" in msg
