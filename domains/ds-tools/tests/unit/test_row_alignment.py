"""Row-identity and OOF-alignment regression tests.

The 2026-06-11-20-49-35 s6e5 run reported roc_auc 0.9897 from a logit
stack whose base models never beat 0.9484. Root cause was a chain of
row-alignment failures:

* ``add_lag_features`` left the frame re-sorted at FE iteration 4;
* ``build_augmented_split`` re-drew its holdout positionally on the
  re-sorted frame (same seed, different rows), sklearn's stratified
  splitter emits the identical *label sequence* either way, so every
  per-model score still looked honest;
* ``row_id_hash`` was computed over the *sorted* index of a reset
  RangeIndex, so arrays covering different rows carried the same hash
  and the meta-learner stacked them as if aligned, averaging
  independent "label + noise" columns into a fake 0.99 AUC.

These tests pin the invariants that break that chain: stable row uids,
holdout pinning by uid, order-sensitive alignment hashes, and original
row order on the unlabelled output.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import (
    AugmentWithExternalParams,
    BuildAugmentedSplitParams,
    ConcatTrainTestParams,
    DropColsParams,
    SplitOffUnlabelledParams,
)
from governor_ds_tools.tools._helpers import (
    _ROW_UID_COLUMN,
    ensure_row_uids,
    ordered_row_id_hash,
    prepare_tree_features,
)
from governor_ds_tools.tools.cleaning import (
    augment_with_external,
    concat_train_test,
    drop_columns,
    split_off_unlabelled,
)
from governor_ds_tools.tools.feature_eng import (
    build_augmented_split,
)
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


def _train(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "TyreLife": rng.integers(1, 30, size=n).astype(float),
            "PitNextLap": rng.integers(0, 2, size=n),
        }
    )


def _test_frame(n: int = 30, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "id": np.arange(1000, 1000 + n),
            "TyreLife": rng.integers(1, 30, size=n).astype(float),
        }
    )


def _external(n: int = 50, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "id": np.arange(5000, 5000 + n),
            "TyreLife": rng.integers(1, 30, size=n).astype(float),
            "PitNextLap": rng.integers(0, 2, size=n),
        }
    )


# ---------------------------------------------------------------------------
# ordered_row_id_hash
# ---------------------------------------------------------------------------


def test_hash_is_order_sensitive() -> None:
    idx_a = pd.Index([3, 1, 2])
    idx_b = pd.Index([1, 2, 3])
    assert ordered_row_id_hash(idx_a) != ordered_row_id_hash(idx_b)
    assert ordered_row_id_hash(idx_b) == ordered_row_id_hash(pd.Index([1, 2, 3]))


def test_hash_distinguishes_reset_range_indexes_via_uids() -> None:
    """Two same-size holdouts of *different rows* must not share a hash.

    With a reset RangeIndex both hash identically, that is the
    degenerate case that let misaligned arrays stack. The uid index
    carried by split outputs is what breaks the tie.
    """
    same_range_a = pd.RangeIndex(5)
    same_range_b = pd.RangeIndex(5)
    assert ordered_row_id_hash(same_range_a) == ordered_row_id_hash(same_range_b)
    uid_a = pd.Index([0, 4, 7, 9, 12])
    uid_b = pd.Index([0, 3, 7, 9, 12])
    assert ordered_row_id_hash(uid_a) != ordered_row_id_hash(uid_b)


# ---------------------------------------------------------------------------
# ensure_row_uids / prepare_tree_features
# ---------------------------------------------------------------------------


def test_ensure_row_uids_assigns_preserves_and_clears_pin() -> None:
    ledger = _ledger_with(_holdout_uids={"dataset": np.array([1, 2, 3])})
    df = _train(10)
    df2, created = _run(ensure_row_uids(ledger, df))
    assert created
    assert list(df2[_ROW_UID_COLUMN]) == list(range(10))
    # Regeneration invalidates every pin: regenerated arange uids
    # numerically overlap old pin values, so a stale pin would silently
    # select wrong rows.
    assert _get(ledger, "_holdout_uids") is None
    df3, created_again = _run(ensure_row_uids(ledger, df2))
    assert not created_again
    assert df3 is df2


def test_row_uid_never_a_model_feature() -> None:
    ledger = _ledger_with()
    df, _ = _run(ensure_row_uids(ledger, _train(10)))
    feature_cols, _, _ = prepare_tree_features(df, {"PitNextLap"})
    assert _ROW_UID_COLUMN not in feature_cols


def test_drop_columns_refuses_row_uid() -> None:
    ledger = _ledger_with()
    df, _ = _run(ensure_row_uids(ledger, _train(10)))
    _run(ledger.put("dataset", df))
    result = _run(
        drop_columns(
            ledger,
            DropColsParams(dataset="dataset", columns=[_ROW_UID_COLUMN]),
        )
    )
    assert "Error" in result.message
    assert _ROW_UID_COLUMN in _get(ledger, "dataset").columns


# ---------------------------------------------------------------------------
# build_augmented_split: holdout pinned across frame re-sorts
# ---------------------------------------------------------------------------


def _augmented_ledger() -> StateLedger:
    ledger = _ledger_with(
        dataset=_train(80),
        test=_test_frame(30),
        ext=_external(50),
    )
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
        augment_with_external(
            ledger,
            AugmentWithExternalParams(
                dataset="dataset",
                external="ext",
                target_col="PitNextLap",
            ),
        )
    )
    return ledger


def test_build_split_holdout_pinned_across_resort() -> None:
    ledger = _augmented_ledger()
    r1 = _run(
        build_augmented_split(
            ledger,
            BuildAugmentedSplitParams(dataset="dataset", target_col="PitNextLap"),
        )
    )
    assert "Error" not in r1.message
    test1 = _get(ledger, "test_data")
    uids1 = test1[_ROW_UID_COLUMN].to_numpy()

    # Simulate an FE step that re-sorts the panel between iterations.
    df = _get(ledger, "dataset")
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    _run(ledger.put("dataset", shuffled))

    r2 = _run(
        build_augmented_split(
            ledger,
            BuildAugmentedSplitParams(dataset="dataset", target_col="PitNextLap"),
        )
    )
    assert "Error" not in r2.message
    assert "pinned" in r2.message
    test2 = _get(ledger, "test_data")
    uids2 = test2[_ROW_UID_COLUMN].to_numpy()

    # Same rows, same (uid-sorted) order, same alignment hash.
    np.testing.assert_array_equal(uids1, uids2)
    np.testing.assert_array_equal(
        test1["id"].to_numpy(),
        test2["id"].to_numpy(),
    )
    assert ordered_row_id_hash(test1.index) == ordered_row_id_hash(test2.index)
    # The index carries the uids, not a degenerate RangeIndex.
    np.testing.assert_array_equal(test1.index.to_numpy(), uids1)


def test_build_split_unlabelled_kept_in_original_order() -> None:
    ledger = _augmented_ledger()

    # Re-sort the panel before the split, as a lag/trend FE step would.
    df = _get(ledger, "dataset")
    shuffled = df.sample(frac=1.0, random_state=11).reset_index(drop=True)
    _run(ledger.put("dataset", shuffled))

    _run(
        build_augmented_split(
            ledger,
            BuildAugmentedSplitParams(dataset="dataset", target_col="PitNextLap"),
        )
    )
    unlab = _get(ledger, "unlabelled_test")
    # uid order == concat order == original test-file order, so the
    # positional prediction→id mapping in generate_submission holds.
    assert list(unlab["id"]) == list(_test_frame(30)["id"])
    np.testing.assert_array_equal(
        unlab.index.to_numpy(),
        unlab[_ROW_UID_COLUMN].to_numpy(),
    )


def test_split_off_unlabelled_restores_original_order() -> None:
    ledger = _ledger_with(dataset=_train(80), test=_test_frame(30))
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
    df = _get(ledger, "dataset")
    shuffled = df.sample(frac=1.0, random_state=13).reset_index(drop=True)
    _run(ledger.put("dataset", shuffled))

    result = _run(
        split_off_unlabelled(
            ledger,
            SplitOffUnlabelledParams(dataset="dataset"),
        )
    )
    assert "Error" not in result.message
    labelled = _get(ledger, "dataset")
    unlab = _get(ledger, "unlabelled_test")
    assert list(labelled["id"]) == list(_train(80)["id"])
    assert list(unlab["id"]) == list(_test_frame(30)["id"])


# ---------------------------------------------------------------------------
# Pin scoping, reserved-column guards, and one-sided uid states
# ---------------------------------------------------------------------------


def test_pin_is_scoped_per_dataset_ref() -> None:
    """A pin made while probing one dataset never selects rows of another.

    uid values are a per-frame arange namespace, so a global pin written
    for a 100-row probe frame would numerically 'match' rows of the main
    dataset and silently shrink/skew its holdout.
    """
    from governor_ds_tools.tools._helpers import (
        _get_pinned_holdout_uids,
        _store_pinned_holdout_uids,
    )

    ledger = _ledger_with()
    _run(_store_pinned_holdout_uids(ledger, "ext", np.arange(20)))
    assert _run(_get_pinned_holdout_uids(ledger, "dataset")) is None
    pinned_ext = _run(_get_pinned_holdout_uids(ledger, "ext"))
    assert pinned_ext is not None
    assert len(pinned_ext) == 20
    # Empty pins are unusable (np.isin against [] is vacuously True).
    _run(_store_pinned_holdout_uids(ledger, "empty", np.array([])))
    assert _run(_get_pinned_holdout_uids(ledger, "empty")) is None


def test_scale_features_refuses_row_uid() -> None:
    from governor_ds_tools.schemas import ScaleFeaturesParams
    from governor_ds_tools.tools.feature_eng import scale_features

    ledger = _ledger_with()
    df, _ = _run(ensure_row_uids(ledger, _train(20)))
    _run(ledger.put("dataset", df))
    result = _run(
        scale_features(
            ledger,
            ScaleFeaturesParams(
                dataset="dataset",
                columns=["TyreLife", _ROW_UID_COLUMN],
            ),
        )
    )
    assert "Error" in result.message
    assert _ROW_UID_COLUMN in result.message
    out = _get(ledger, "dataset")
    assert list(out[_ROW_UID_COLUMN]) == list(range(20))


def test_concat_handles_one_sided_uid_without_crash() -> None:
    """Train frame has uids (from a prior fit), raw test CSV does not."""
    ledger = _ledger_with(test=_test_frame(30))
    df, _ = _run(ensure_row_uids(ledger, _train(80)))
    _run(ledger.put("dataset", df))
    result = _run(
        concat_train_test(
            ledger,
            ConcatTrainTestParams(
                train="dataset",
                test="test",
                target_col="PitNextLap",
            ),
        )
    )
    assert "Error" not in result.message
    unified = _get(ledger, "dataset")
    col = unified[_ROW_UID_COLUMN]
    assert not col.isna().any()
    assert col.is_unique
    # Fresh panel uids ⇒ any earlier pin must be gone.
    assert _get(ledger, "_holdout_uids") is None


def test_external_uids_disjoint_from_competition_namespace() -> None:
    """External rows get negative uids, they can never collide with the
    non-negative ids of competition rows held in other ledger frames."""
    ledger = _augmented_ledger()
    df = _get(ledger, "dataset")
    aug_mask = df["_split"] == "augment"
    assert (df.loc[aug_mask, _ROW_UID_COLUMN] < 0).all()
    assert (df.loc[~aug_mask, _ROW_UID_COLUMN] >= 0).all()
    assert df[_ROW_UID_COLUMN].is_unique


def test_resample_reuses_pinned_holdout() -> None:
    """resample evaluates on the same pinned rows as every other split
    producer, with the uid-valued index OOF hashing expects."""
    from governor_ds_tools.schemas import ResampleParams
    from governor_ds_tools.tools.feature_eng import resample

    rng = np.random.default_rng(5)
    n = 400
    df = pd.DataFrame(
        {
            "x0": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "PitNextLap": (rng.random(n) < 0.25).astype(int),
        }
    )
    ledger = _ledger_with(dataset=df)

    from governor_ds_tools.tools._helpers import (
        load_or_split_train_test,
    )

    split = _run(
        load_or_split_train_test(
            ledger,
            "dataset",
            "PitNextLap",
            caller="test",
        )
    )
    pinned_index = list(split.x_test.index)

    # Clear the cached split so resample is the next producer.
    _run(ledger.put("train_data", None))
    _run(ledger.put("test_data", None))

    result = _run(
        resample(
            ledger,
            ResampleParams(
                dataset="dataset",
                target_col="PitNextLap",
                method="random_oversample",
            ),
        )
    )
    assert "Error" not in result.message
    test_df = _get(ledger, "test_data")
    assert list(test_df.index) == pinned_index
