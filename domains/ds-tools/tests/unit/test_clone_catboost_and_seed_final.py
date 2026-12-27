"""Regression tests for two bugs surfaced by the 2026-05-29-03-31 s6e5 run.

Bug A, ``sklearn.base.clone`` fails on CatBoost with ``cat_features=``.
  Audit call 54: ``stack_models`` errored with
  ``"RuntimeError: Cannot clone object CatBoostClassifier(cat_features=
  ['Driver', 'Race'], …), as the constructor either does not set or
  modifies parameter cat_features"``. Root cause: sklearn's clone does
  an ``is`` identity check after round-tripping params through
  ``__init__``; CatBoost makes a defensive copy of mutable param values
  like list-valued ``cat_features``, so the identity check fails even
  though equality holds. Fix in ``_clone_without_early_stopping``: fall
  back to ``type(base)(**get_params(deep=False))`` when sklearn's
  clone refuses with "Cannot clone object …".

Bug B, ``train_final_model`` refused seed-ensemble bundles.
  Audit call 58: after ``fit_seed_ensemble`` produced a 0.9462 LightGBM
  bundle, ``train_final_model`` refused with ``"'best_model' is a
  seed-ensemble bundle (7 × lightgbm with sequenced seeds), not a single
  estimator"``. The final deliverable then fell back to whichever
  prior single base had been best, losing the ensemble's variance-
  reduction gain. Fix: detect the bundle, refit each base on 100% of
  data, repackage into a new bundle stored as ``final_model``.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.base import clone as sk_clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from governor_ds_tools.schemas import (
    FitSeedEnsembleParams,
    StackModelsParams,
    TrainFinalModelParams,
)
from governor_ds_tools.tools.classification import (
    _clone_without_early_stopping,
    fit_seed_ensemble,
    stack_models,
    train_final_model,
)
from governor_mcp_kit.ledger import StateLedger

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _toy_dataset(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Small binary-classification frame with one categorical column."""
    rng = np.random.default_rng(seed)
    cat = rng.choice(["A", "B", "C"], size=n)
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    y = ((x0 + 0.7 * x1 + (cat == "A").astype(float)) > 0).astype(int)
    df = pd.DataFrame({"cat": cat, "x0": x0, "x1": x1, "target": y})
    df["cat"] = df["cat"].astype("category")
    return df


def _ledger_with(**objs: Any) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        for k, v in objs.items():
            await ledger.put(k, v)

    asyncio.run(_put())
    return ledger


# ---------------------------------------------------------------------------
# Bug A, clone() on CatBoost with cat_features
# ---------------------------------------------------------------------------


class TestCloneWithoutEarlyStopping:
    def test_catboost_with_cat_features_clones_cleanly(self) -> None:
        # The exact shape from the 03:31 audit: list-valued cat_features
        # named by column. sklearn.base.clone raises on this; the
        # fallback in _clone_without_early_stopping must absorb it.
        from catboost import CatBoostClassifier

        base = CatBoostClassifier(
            cat_features=["Driver", "Race"],
            iterations=10,
            early_stopping_rounds=5,
            random_seed=42,
            verbose=0,
        )
        # Demonstrate that the underlying sklearn.base.clone DOES fail
        # , this pins the bug shape so the test stays meaningful if
        # CatBoost ever changes its behaviour.
        with pytest.raises(RuntimeError, match="Cannot clone object"):
            sk_clone(base)

        cloned = _clone_without_early_stopping(base)
        assert isinstance(cloned, CatBoostClassifier)
        # cat_features round-trips
        assert cloned.get_params().get("cat_features") == ["Driver", "Race"]
        # early_stopping_rounds stripped (so a refit on full data doesn't
        # need an eval_set)
        assert cloned.get_params().get("early_stopping_rounds") is None

    def test_sklearn_estimator_still_clones_via_sklearn_path(self) -> None:
        # Make sure the fallback hasn't displaced the normal sklearn-clone
        # path for ordinary estimators. LogisticRegression has no early-
        # stopping knobs; cloning should produce a fresh unfit instance.
        base = LogisticRegression(C=0.5, random_state=7)
        cloned = _clone_without_early_stopping(base)
        assert isinstance(cloned, LogisticRegression)
        assert cloned.C == 0.5
        assert cloned.random_state == 7
        # Fresh, no fitted attributes carried over.
        assert not hasattr(cloned, "coef_")

    def test_pipeline_still_clones_via_sklearn_path(self) -> None:
        # Pipelines were the original motivating reason for using
        # sklearn.base.clone in the first place, get_params(deep=False)
        # returns a `steps=...` shape that *would* work for Pipeline,
        # but historically reconstruction via deep=True flattened steps
        # was the failure mode being avoided. Either way the sklearn path
        # is preferred. This test pins that Pipelines still clone OK
        # after my fallback was inserted.
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, random_state=7)),
            ]
        )
        cloned = _clone_without_early_stopping(pipe)
        assert isinstance(cloned, Pipeline)
        names = [n for n, _ in cloned.steps]
        assert names == ["scaler", "clf"]
        assert cloned.named_steps["clf"].C == 0.5

    def test_non_clone_runtimeerror_still_propagates(self) -> None:
        # Defensive: the fallback only triggers on the specific sklearn
        # "Cannot clone object …" message. Any other RuntimeError from
        # clone (or anywhere else in the path) must still bubble up.
        class _Broken:
            def get_params(self, deep: bool = True) -> dict[str, Any]:
                raise RuntimeError("something else entirely")

            def set_params(self, **kw: object) -> None:
                pass

        with pytest.raises(RuntimeError, match="something else"):
            _clone_without_early_stopping(_Broken())


# ---------------------------------------------------------------------------
# Bug A, stack_models end-to-end with a CatBoost cat_features base
# ---------------------------------------------------------------------------


def test_stack_models_does_not_fail_on_catboost_cat_features() -> None:
    """End-to-end repro of the 03:31 audit's stack_models error.

    The agent fit a CatBoost with cat_features=['Driver','Race'], then
    asked stack_models to use it as a base. The CV loop cloned each
    base, which raised on the CatBoost. With the clone fix in place,
    stack_models must complete without error.
    """
    from catboost import CatBoostClassifier

    df = _toy_dataset(n=300)
    # Fit a CatBoost with cat_features mimicking the audit shape.
    cb = CatBoostClassifier(
        cat_features=["cat"],
        iterations=30,
        random_seed=42,
        verbose=0,
    )
    feat_cols = ["cat", "x0", "x1"]
    cb.fit(df[feat_cols], df["target"])

    # Fit a lightgbm to use as the second base, LightGBM also needs
    # the categorical to be category dtype, which the helper produces.
    lgb = LGBMClassifier(
        n_estimators=30,
        verbose=-1,
        random_state=42,
    ).fit(df[feat_cols], df["target"])

    ledger = _ledger_with(
        dataset=df,
        test_data=df.iloc[:60],
        model_catboost=cb,
        model_lightgbm=lgb,
    )

    result = asyncio.run(
        stack_models(
            ledger,
            StackModelsParams(
                dataset="dataset",
                models=["model_catboost", "model_lightgbm"],
                target_col="target",
            ),
        )
    )
    msg = result.message or ""
    # The original failure mode surfaced this exact string. If the fix
    # regresses, it'll be back.
    assert "Cannot clone object" not in msg, msg
    # And the run actually completed.
    assert "Stacking ensemble built" in msg or "Error" not in msg, msg


# ---------------------------------------------------------------------------
# Bug B, train_final_model refits seed-ensemble bundles
# ---------------------------------------------------------------------------


def test_train_final_model_refits_seed_ensemble_bundle() -> None:
    """``train_final_model`` previously refused bundles; now it refits them.

    Drives the full path: fit_seed_ensemble produces a bundle, set it as
    'best_model', call train_final_model with model='best_model'. The
    resulting 'final_model' must be a bundle of the same shape, with
    each base refit on 100% of data.
    """
    df = _toy_dataset(n=300)
    # Use numeric-only features for the seed-ensemble so we don't have
    # to thread CatBoost's cat_features through the bundle test, that
    # path is covered above. The bundle-refit logic is identical across
    # model_types.
    ds = df.drop(columns=["cat"])
    ledger = _ledger_with(dataset=ds, test_data=ds.iloc[:60])

    # Fit a 2-seed LightGBM ensemble.
    ens_result = asyncio.run(
        fit_seed_ensemble(
            ledger,
            FitSeedEnsembleParams(
                dataset="dataset",
                target_col="target",
                model_type="lightgbm",
                n_seeds=2,
                params={"n_estimators": 20, "verbose": -1},
            ),
        )
    )
    assert "Error" not in (ens_result.message or "")

    # fit_seed_ensemble stores the bundle as 'model' and
    # 'model_seed_ensemble' and competes for best_model promotion.
    # The bundle becomes 'best_model' by virtue of being the only fit.
    async def _get_best() -> object:
        return await ledger.get("best_model")

    best = asyncio.run(_get_best())
    assert isinstance(best, dict)
    assert best.get("mode") == "seed_ensemble"
    n_seeds = len(best["base_models"])

    # Now run train_final_model. Previously this refused with "is a
    # seed-ensemble bundle … not a single estimator"; now it must
    # produce a bundle.
    result = asyncio.run(
        train_final_model(
            ledger,
            TrainFinalModelParams(
                dataset="dataset",
                target_col="target",
                model="best_model",
            ),
        )
    )
    msg = result.message or ""
    assert "Error" not in msg, msg
    assert "seed-ensemble" in msg
    assert "100% of data" in msg

    # final_model is a bundle of the same shape
    async def _get_final() -> object:
        return await ledger.get("final_model")

    final = asyncio.run(_get_final())
    assert isinstance(final, dict)
    assert final.get("mode") == "seed_ensemble"
    assert final.get("model_type") == "lightgbm"
    assert len(final["base_models"]) == n_seeds
    # feature_names_in_ stamped on the bundle.
    assert "feature_names_in_" in final
    # Each base is fitted (it'd raise NotFittedError otherwise).
    sample_x = ds.drop(columns=["target"]).iloc[:5]
    for base in final["base_models"]:
        base.predict(sample_x)  # smoke test: doesn't raise

    # Sentinel flag set, mirroring the single-fit path.
    async def _get_flag() -> bool:
        return bool(await ledger.get("_final_model_trained_on_all_rows"))

    assert asyncio.run(_get_flag()) is True


def test_train_final_model_seed_ensemble_uses_full_dataset() -> None:
    """Each base in the refit bundle must have seen every row.

    The semantic of train_final_model is "fit on 100% of data." The
    bundle-refit branch must honor that, each base sees all len(df)
    rows, not just the original 80/20 split. We can't directly inspect
    LightGBM's seen-row count, but we can verify the bases differ from
    the in-flight ones (which were fit on the split): predict on the
    full dataset with each, mean-aggregate, and expect a different
    bundle output than the in-flight bundle would have produced.
    """
    df = _toy_dataset(n=300, seed=1).drop(columns=["cat"])
    ledger = _ledger_with(dataset=df, test_data=df.iloc[:60])
    asyncio.run(
        fit_seed_ensemble(
            ledger,
            FitSeedEnsembleParams(
                dataset="dataset",
                target_col="target",
                model_type="lightgbm",
                n_seeds=2,
                params={"n_estimators": 20, "verbose": -1},
            ),
        )
    )
    in_flight = _get(ledger, "best_model")
    asyncio.run(
        train_final_model(
            ledger,
            TrainFinalModelParams(
                dataset="dataset",
                target_col="target",
                model="best_model",
            ),
        )
    )
    final = _get(ledger, "final_model")

    # Both are 2-seed LightGBM bundles. The in-flight saw ~80% of rows
    # (the train split). The final saw 100%. Their predicted probabilities
    # on row 0 are unlikely to be identical given different training sets.
    # We test by comparing the average proba on the full frame.
    feats = df.drop(columns=["target"])
    in_flight_p = np.mean([m.predict_proba(feats)[:, 1] for m in in_flight["base_models"]], axis=0)
    final_p = np.mean([m.predict_proba(feats)[:, 1] for m in final["base_models"]], axis=0)
    # Same shape …
    assert in_flight_p.shape == final_p.shape == (len(df),)
    # … but not the same predictions (within tolerance, they're trained
    # on different data and would have to coincidentally match across
    # 300 rows to pass np.allclose).
    assert not np.allclose(in_flight_p, final_p, atol=1e-6)


# Tiny utility, async-aware ledger.get
async def _get_async(ledger: StateLedger, key: str) -> object:
    return await ledger.get(key)


def _get(ledger: StateLedger, key: str) -> object:
    return asyncio.run(_get_async(ledger, key))
