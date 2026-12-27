"""Tests for holdout row-uid pinning and blend row_id_hash validation.

Covers:
  1. ``_holdout_uids`` are set on first split and reused when columns
     drift (FE adds/drops features between iterations).
  2. ``row_id_hash`` is stable across iterations that share pinned uids:
     including when FE re-sorts the frame between iterations (the
     2026-06-11 s6e5 misalignment bug).
  3. ``blend_iteration_models`` rejects bases whose OOF hash doesn't
     match the current holdout.
  4. ``fit_knn`` with different ``model_key`` values produces separate
     ledger entries and OOF files.
  5. ``fit_mlp`` with different ``model_key`` values produces separate
     ledger entries and OOF files.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import FitKNNParams, FitMLPParams
from governor_ds_tools.tools._helpers import (
    _get_pinned_holdout_uids,
    load_or_split_train_test,
    ordered_row_id_hash,
)
from governor_ds_tools.tools.classification import (
    fit_knn,
    fit_mlp,
)
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_setup())
    return ledger


def _binary_dataset(n: int = 400, extra_col: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x0 = rng.normal(0, 1, n)
    x1 = rng.normal(0, 1, n)
    target = ((x0**2 + x1**2) > 1.5).astype(int)
    d: dict[str, Any] = {"x0": x0, "x1": x1, "target": target}
    if extra_col:
        d["x2"] = rng.normal(0, 1, n)
    return pd.DataFrame(d)


# -----------------------------------------------------------------------
# 1. Holdout uids are pinned on first split and reused on drift
# -----------------------------------------------------------------------


def test_holdout_uids_pinned_and_reused_on_column_drift() -> None:
    """After first split pins uids, adding a column reuses them."""
    df = _binary_dataset(400)
    ledger = _ledger_with(df)

    async def _run() -> None:
        # First split, pins the holdout uids.
        split1 = await load_or_split_train_test(
            ledger,
            "dataset",
            "target",
            caller="test",
        )
        hash1 = ordered_row_id_hash(split1.x_test.index)
        pinned = await _get_pinned_holdout_uids(ledger, "dataset")
        assert pinned is not None
        assert len(pinned) == len(split1.x_test)

        # Simulate FE adding a column: real FE tools mutate the stored
        # frame (which now carries _row_uid) rather than rebuilding it.
        df2 = (await ledger.get("dataset")).copy()
        df2["x2"] = np.random.default_rng(1).normal(0, 1, len(df2))
        await ledger.put("dataset", df2)
        # Clear cached train/test so load_or_split_train_test goes
        # through the fresh-split path (which should use pinned uids).
        keys = await ledger.list_keys()
        if "train_data" in keys:
            await ledger.put("train_data", None)
        if "test_data" in keys:
            await ledger.put("test_data", None)

        split2 = await load_or_split_train_test(
            ledger,
            "dataset",
            "target",
            caller="test",
        )
        hash2 = ordered_row_id_hash(split2.x_test.index)

        # The holdout rows are the same despite the column change.
        assert hash1 == hash2
        assert len(split2.x_test.columns) == 3  # x0, x1, x2

    asyncio.run(_run())


# -----------------------------------------------------------------------
# 2. row_id_hash stability across iterations, including frame re-sorts
# -----------------------------------------------------------------------


def test_row_id_hash_stable_when_frame_is_resorted() -> None:
    """A re-sorted frame between iterations keeps the same holdout rows.

    Regression for the 2026-06-11 s6e5 run: FE iteration 4 re-sorted the
    panel, positional pinning selected different rows whose stratified
    label *sequence* was coincidentally identical, and the stack averaged
    predictions for different rows into a fake 0.99 AUC.
    """
    df = _binary_dataset(400)
    df["marker"] = np.arange(400.0)  # row-identity probe
    ledger = _ledger_with(df)

    async def _run() -> None:
        split1 = await load_or_split_train_test(
            ledger,
            "dataset",
            "target",
            caller="test",
        )
        h1 = ordered_row_id_hash(split1.x_test.index)
        markers1 = split1.x_test["marker"].to_numpy()

        # Iteration 2: FE re-sorts the frame (what add_lag_features used
        # to leave behind) and adds a column.
        df2 = (await ledger.get("dataset")).copy()
        df2 = df2.sort_values("x0").reset_index(drop=True)
        df2["x2"] = 1.0
        await ledger.put("dataset", df2)
        await ledger.put("train_data", None)
        await ledger.put("test_data", None)

        split2 = await load_or_split_train_test(
            ledger,
            "dataset",
            "target",
            caller="test",
        )
        h2 = ordered_row_id_hash(split2.x_test.index)
        markers2 = split2.x_test["marker"].to_numpy()

        # Same rows, same order, same hash, despite the re-sort.
        assert h1 == h2
        np.testing.assert_array_equal(markers1, markers2)

    asyncio.run(_run())


# -----------------------------------------------------------------------
# 3. blend_iteration_models rejects misaligned bases
# -----------------------------------------------------------------------


def test_blend_rejects_misaligned_row_id_hash() -> None:
    """Archived bases with a different row_id_hash are skipped."""
    from governor_ds_tools.schemas import BlendIterationModelsParams
    from governor_ds_tools.tools.classification import (
        blend_iteration_models,
    )

    n = 400
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "x0": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "target": rng.choice([0, 1], n),
        }
    )
    ledger = _ledger_with(df)

    async def _run() -> str:
        from sklearn.ensemble import GradientBoostingClassifier

        # Do a proper split to set up test_data.
        split = await load_or_split_train_test(
            ledger,
            "dataset",
            "target",
            caller="test",
        )
        train_df = split.x_train.copy()
        train_df["target"] = split.y_train
        test_df = split.x_test.copy()
        test_df["target"] = split.y_test
        await ledger.put("train_data", train_df)
        await ledger.put("test_data", test_df)

        # Archive two iteration models.
        for i in [1, 2]:
            model = GradientBoostingClassifier(
                n_estimators=10,
                random_state=i,
            )
            model.fit(split.x_train, split.y_train)
            await ledger.put(f"_iteration_best_model_{i}", model)
            await ledger.put(
                f"_iteration_best_config_{i}",
                {
                    "feature_columns": list(split.x_train.columns),
                },
            )

        # Create OOF manifest entries, iter 1 has wrong hash.
        real_hash = ordered_row_id_hash(split.x_test.index)
        fake_hash = "0000000000000000000000000000000000000000"
        manifest = {
            "models": {
                "_oof_fit_lightgbm_iter1": {
                    "fit_tool": "fit_lightgbm",
                    "iteration": 1,
                    "row_id_hash": fake_hash,
                    "n_rows": len(split.x_test),
                },
                "_oof_fit_lightgbm_iter2": {
                    "fit_tool": "fit_lightgbm",
                    "iteration": 2,
                    "row_id_hash": real_hash,
                    "n_rows": len(split.x_test),
                },
            },
        }
        await ledger.put("_oof_manifest", manifest)

        params = BlendIterationModelsParams(
            target_col="target",
            min_iterations=1,
        )
        result = await blend_iteration_models(ledger, params)
        return result.message

    msg = asyncio.run(_run())
    assert "row_id_hash mismatch" in msg


# -----------------------------------------------------------------------
# 4. fit_knn model_key produces separate ledger entries
# -----------------------------------------------------------------------


def test_fit_knn_model_key_separate_entries() -> None:
    """Two fit_knn calls with different model_key produce distinct ledger keys."""
    df = _binary_dataset(400)
    ledger = _ledger_with(df)

    async def _run() -> None:
        params_k3 = FitKNNParams(
            dataset="dataset",
            target_col="target",
            n_neighbors=3,
            model_key="model_knn_k3",
        )
        params_k30 = FitKNNParams(
            dataset="dataset",
            target_col="target",
            n_neighbors=30,
            model_key="model_knn_k30",
        )
        r1 = await fit_knn(ledger, params_k3)
        r2 = await fit_knn(ledger, params_k30)

        assert "model_knn_k3" in r1.message
        assert "model_knn_k30" in r2.message

        # Both models stored under their respective keys.
        m1 = await ledger.get("model_knn_k3")
        m2 = await ledger.get("model_knn_k30")
        assert m1 is not m2

        # OOF manifest has separate entries.
        manifest = await ledger.get("_oof_manifest")
        oof_names = list(manifest["models"].keys())
        assert any("knn_k3" in n for n in oof_names)
        assert any("knn_k30" in n for n in oof_names)

    asyncio.run(_run())


# -----------------------------------------------------------------------
# 5. fit_mlp model_key produces separate ledger entries
# -----------------------------------------------------------------------


def test_fit_mlp_model_key_separate_entries() -> None:
    """Two fit_mlp calls with different model_key produce distinct ledger keys."""
    df = _binary_dataset(400)
    ledger = _ledger_with(df)

    async def _run() -> None:
        params_default = FitMLPParams(
            dataset="dataset",
            target_col="target",
            model_key="model_mlp",
        )
        params_wide = FitMLPParams(
            dataset="dataset",
            target_col="target",
            model_key="model_mlp_wide",
            params={"hidden_layer_sizes": (256, 128)},
        )
        r1 = await fit_mlp(ledger, params_default)
        r2 = await fit_mlp(ledger, params_wide)

        assert "model_mlp'" in r1.message or "model_mlp'." in r1.message
        assert "model_mlp_wide" in r2.message

        m1 = await ledger.get("model_mlp")
        m2 = await ledger.get("model_mlp_wide")
        assert m1 is not m2

        manifest = await ledger.get("_oof_manifest")
        oof_names = list(manifest["models"].keys())
        assert any("fit_mlp" in n and "wide" not in n for n in oof_names)
        assert any("mlp_wide" in n for n in oof_names)

    asyncio.run(_run())
