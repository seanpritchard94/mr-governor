"""Regression test for blend_models against seed-ensemble bundles.

The 2026-05-26-14-37-01-playground-series-s6e5 run crashed inside
blend_models with ``AttributeError: 'dict' object has no attribute
'predict_proba'`` because one of the listed models was a
fit_seed_ensemble bundle (a dict, not a sklearn estimator). The same
shape was already handled in stack_models / calc_metrics / eval_report
via the bundle-aware predict helpers; this test pins blend_models to
the same behavior.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from governor_ds_tools.schemas import (
    BlendModelsParams,
    FitSeedEnsembleParams,
)
from governor_ds_tools.tools.classification import (
    blend_models,
    fit_seed_ensemble,
)
from governor_ds_tools.tools.evaluation import _is_seed_ensemble
from governor_mcp_kit.ledger import StateLedger


def _imbalanced_binary_dataset(n: int = 800, minority_frac: float = 0.3) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_pos = int(n * minority_frac)
    y = np.concatenate([np.ones(n_pos), np.zeros(n - n_pos)]).astype(int)
    rng.shuffle(y)
    x = rng.normal(size=(n, 3)) + y[:, None] * 0.6
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "target": y})


def test_blend_models_handles_seed_ensemble_bundle() -> None:
    df = _imbalanced_binary_dataset()
    feats = ["x0", "x1", "x2"]

    # Two ordinary single-fit estimators stand in for the
    # model_xgboost / model_catboost / model_mlp slots of the failing
    # run. The third "model" is a seed-ensemble bundle stored under
    # 'best_model', mirroring how fit_seed_ensemble's result is the
    # tracker's best at the moment blend_models is called.
    m_xgb = XGBClassifier(n_estimators=20, max_depth=3, random_state=42).fit(
        df[feats],
        df["target"],
    )
    m_lgb = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
        df[feats],
        df["target"],
    )

    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("test_data", df.iloc[:200].copy())
        await ledger.put("model_xgboost", m_xgb)
        await ledger.put("model_lightgbm", m_lgb)
        await ledger.put("_config_target_metric", "roc_auc")

    asyncio.run(_setup())

    # Build a real seed-ensemble bundle and alias it as 'best_model',
    # the exact key the failing s6e5 run referenced.
    asyncio.run(
        fit_seed_ensemble(
            ledger,
            FitSeedEnsembleParams(
                dataset="dataset",
                target_col="target",
                model_type="lightgbm",
                n_seeds=3,
                params={"n_estimators": 15},
            ),
        )
    )

    async def _alias_best() -> None:
        bundle = await ledger.get("model_seed_ensemble")
        assert _is_seed_ensemble(bundle), "fixture precondition: bundle shape"
        await ledger.put("best_model", bundle)

    asyncio.run(_alias_best())

    result = asyncio.run(
        blend_models(
            ledger,
            BlendModelsParams(
                models=["best_model", "model_xgboost", "model_lightgbm"],
                dataset="dataset",
                target_col="target",
            ),
        )
    )

    assert "Error:" not in result.message, result.message
    assert "AttributeError" not in result.message
    assert "roc_auc" in result.message
    assert result.metrics is not None
    score = result.metrics.get("roc_auc")
    assert score is not None
    # Soft sanity check: the bases are all weakly informative on this
    # noisy-but-learnable dataset, so the blend should beat random.
    assert score > 0.5
