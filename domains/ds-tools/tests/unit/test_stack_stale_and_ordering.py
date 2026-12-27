"""Tests for two stack_models fixes from the 2026-05-21-13-11-53 run:

A. ``maybe_update_best_model`` now promotes a fresh fit to best_model
   when the prior best is stale, regardless of score comparison. The
   prior score was against an old feature schema and isn't comparable.

B. ``_stacking_meta_features`` reorders x's columns per base to match
   each base's ``feature_names_in_``, so CatBoost (which matches
   features positionally) no longer errors on a name-set that's
   right but in the wrong order. ``stack_models`` also schema-checks
   each component upfront, turning a ~13-minute CV-loop failure into
   an instant, actionable error.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from governor_ds_tools.schemas import StackModelsParams
from governor_ds_tools.tools._helpers import (
    clear_best_model_stale_flag,
    mark_best_model_stale,
    maybe_update_best_model,
)
from governor_ds_tools.tools.classification import stack_models
from governor_ds_tools.tools.evaluation import (
    _align_columns_to_base,
    _stacking_meta_features,
)
from governor_mcp_kit.ledger import StateLedger

# ---------------------------------------------------------------------------
# A, stale prior best is replaced by a fresh fit regardless of score
# ---------------------------------------------------------------------------


def _make_dummy_estimator() -> object:
    """Cheap stand-in for a fit model. maybe_update_best_model only
    stores it; nothing dereferences attributes in this test path."""
    return {"fake_model": True}


def test_fresh_fit_promotes_when_prior_best_is_stale() -> None:
    """A fit that does NOT beat the prior best should still become the
    new best when the prior is flagged stale, the comparison was
    against an old feature schema."""
    ledger = StateLedger()

    # Seed a prior best (higher score) and flag it stale.
    async def _seed() -> None:
        await maybe_update_best_model(
            ledger,
            _make_dummy_estimator(),
            score=0.95,
            metric_name="roc_auc",
        )
        await mark_best_model_stale(
            ledger,
            reason="resample with method='random_oversample' changed the training split",
        )

    asyncio.run(_seed())

    # New fit at lower score, would normally be ignored.
    async def _new_fit() -> tuple[bool, float | None, str | None]:
        return await maybe_update_best_model(
            ledger,
            _make_dummy_estimator(),
            score=0.90,
            metric_name="roc_auc",
        )

    is_new_best, prior_score, prior_metric = asyncio.run(_new_fit())
    assert is_new_best is True, (
        "Expected the fresh fit to replace the stale prior best, but "
        "it was rejected, the staleness gate isn't unblocking the "
        "comparison."
    )
    assert prior_score == 0.95
    assert prior_metric == "roc_auc"

    # The stale flag should be cleared after the replacement.
    async def _read_flag() -> object:
        try:
            return await ledger.get("_best_model_stale_reason")
        except KeyError:
            return ""

    assert asyncio.run(_read_flag()) == ""

    # And the new score is now tracked.
    async def _read_score() -> float:
        return float(await ledger.get("_best_model_score"))

    assert asyncio.run(_read_score()) == 0.90


def test_higher_score_still_promotes_when_not_stale() -> None:
    """Sanity check that the normal best-overwrite path is unchanged."""
    ledger = StateLedger()

    async def _seed() -> None:
        await maybe_update_best_model(
            ledger,
            _make_dummy_estimator(),
            score=0.85,
            metric_name="roc_auc",
        )

    asyncio.run(_seed())

    async def _better_fit() -> bool:
        result = await maybe_update_best_model(
            ledger,
            _make_dummy_estimator(),
            score=0.95,
            metric_name="roc_auc",
        )
        return result[0]

    assert asyncio.run(_better_fit()) is True


def test_worse_score_rejected_when_not_stale() -> None:
    """Sanity check that a worse fit doesn't displace the prior best
    unless the prior is stale."""
    ledger = StateLedger()

    async def _seed() -> None:
        await maybe_update_best_model(
            ledger,
            _make_dummy_estimator(),
            score=0.95,
            metric_name="roc_auc",
        )
        await clear_best_model_stale_flag(ledger)  # belt-and-braces

    asyncio.run(_seed())

    async def _worse_fit() -> bool:
        result = await maybe_update_best_model(
            ledger,
            _make_dummy_estimator(),
            score=0.80,
            metric_name="roc_auc",
        )
        return result[0]

    assert asyncio.run(_worse_fit()) is False


# ---------------------------------------------------------------------------
# B, column reordering for position-sensitive predict (CatBoost)
# ---------------------------------------------------------------------------


def _balanced_df(n: int = 600) -> pd.DataFrame:
    """3-feature binary classification dataset with learnable signal."""
    rng = np.random.default_rng(0)
    y = (rng.normal(size=n) > 0).astype(int)
    x = rng.normal(size=(n, 3)) + y[:, None] * 0.6
    return pd.DataFrame(
        {
            "feat_a": x[:, 0],
            "feat_b": x[:, 1],
            "feat_c": x[:, 2],
            "target": y,
        }
    )


def test_align_columns_to_base_reorders_when_columns_differ() -> None:
    """The aligner reorders x's columns to match a base's stored
    feature_names_in_, fixing CatBoost's positional matching."""
    df = _balanced_df()
    feats = ["feat_a", "feat_b", "feat_c"]
    model = CatBoostClassifier(
        iterations=10,
        depth=3,
        verbose=0,
        random_seed=42,
    ).fit(df[feats], df["target"])

    # Shuffle the column order; aligner should restore base's order.
    scrambled = df[["feat_c", "feat_a", "feat_b"]]
    aligned = _align_columns_to_base(model, scrambled)
    assert list(aligned.columns) == ["feat_a", "feat_b", "feat_c"]
    # And predicting on the aligned frame should not crash.
    proba = model.predict_proba(aligned[:5])
    assert proba.shape == (5, 2)


def test_stacking_meta_features_works_with_catboost_when_columns_reorder() -> None:
    """A stacking bundle with a CatBoost base should produce
    meta-features even when the input frame has columns in a
    different order than CatBoost was fit on."""
    df = _balanced_df()
    feats = ["feat_a", "feat_b", "feat_c"]
    cat = CatBoostClassifier(
        iterations=10,
        depth=3,
        verbose=0,
        random_seed=42,
    ).fit(df[feats], df["target"])
    lgb = LGBMClassifier(
        n_estimators=10,
        verbose=-1,
        random_state=42,
    ).fit(df[feats], df["target"])

    # Build a synthetic stacking bundle (skipping stack_models because
    # we want to control input column order).
    meta_features_train = np.column_stack(
        [
            cat.predict_proba(df[feats]),
            lgb.predict_proba(df[feats]),
        ]
    )
    from sklearn.linear_model import LogisticRegression

    meta = LogisticRegression(max_iter=200).fit(meta_features_train, df["target"])
    bundle = {
        "meta": meta,
        "base_models": [cat, lgb],
        "n_classes": 2,
        "is_classification": True,
    }

    # Feed a scrambled-order frame, the aligner should fix it for cat
    # while leaving lgb's name-matched path alone.
    scrambled = df[["feat_c", "feat_a", "feat_b"]]
    out = _stacking_meta_features(bundle, scrambled.iloc[:50])
    assert out.shape == (50, 2 * 2)


def test_stack_models_rejects_schema_drifted_base_upfront() -> None:
    """If a stacking component was trained on a different feature
    set than the current dataset, stack_models should surface that
    immediately rather than during the CV loop."""
    df = _balanced_df(n=1000)
    feats = ["feat_a", "feat_b", "feat_c"]

    # model_a is fit on the full 3-feature set.
    model_a = LGBMClassifier(
        n_estimators=10,
        verbose=-1,
        random_state=42,
    ).fit(df[feats], df["target"])
    # model_b is fit on a 2-feature subset.
    model_b = XGBClassifier(
        n_estimators=10,
        random_state=42,
    ).fit(df[["feat_a", "feat_b"]], df["target"])

    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("test_data", df.iloc[:200].copy())
        await ledger.put("model_a", model_a)
        await ledger.put("model_b", model_b)
        await ledger.put("_config_target_metric", "roc_auc")

    asyncio.run(_setup())

    result = asyncio.run(
        stack_models(
            ledger,
            StackModelsParams(
                models=["model_a", "model_b"],
                dataset="dataset",
                target_col="target",
                cv=3,
            ),
        )
    )
    assert "Error:" in result.message
    # The error should name the schema-drifted base and tell the
    # caller to refit it.
    assert "model_b" in result.message
    assert "Refit" in result.message or "refit" in result.message
