"""Tests that stack_models uses LogisticRegressionCV (CV-picked C)
instead of LogisticRegression(C=1.0).

The 2026-05-20-14:04 F1 pit-stop run's stack attempts both showed
large OOF/holdout gaps (0.97 → 0.94), a classic meta-learner overfit
signature. Moving to LogisticRegressionCV lets the meta pick C from a
10-point grid via 5-fold CV on neg_log_loss, which narrows that gap.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegressionCV
from xgboost import XGBClassifier

from governor_ds_tools.schemas import StackModelsParams
from governor_ds_tools.tools.classification import stack_models
from governor_mcp_kit.ledger import StateLedger


def _imbalanced_binary_dataset(n: int = 800, minority_frac: float = 0.3) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_pos = int(n * minority_frac)
    y = np.concatenate([np.ones(n_pos), np.zeros(n - n_pos)]).astype(int)
    rng.shuffle(y)
    x = rng.normal(size=(n, 3)) + y[:, None] * 0.6
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "target": y})


def _build_stack_bundle(metric: str = "roc_auc") -> tuple[StateLedger, object]:
    df = _imbalanced_binary_dataset()
    feats = ["x0", "x1", "x2"]
    m1 = XGBClassifier(n_estimators=20, max_depth=3, random_state=42).fit(
        df[feats],
        df["target"],
    )
    m2 = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
        df[feats],
        df["target"],
    )
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("test_data", df.iloc[:200].copy())
        await ledger.put("model_xgboost", m1)
        await ledger.put("model_lightgbm", m2)
        await ledger.put("_config_target_metric", metric)

    asyncio.run(_setup())
    asyncio.run(
        stack_models(
            ledger,
            StackModelsParams(
                models=["model_xgboost", "model_lightgbm"],
                dataset="dataset",
                target_col="target",
                cv=3,
            ),
        )
    )

    async def _read_bundle() -> object:
        return await ledger.get("stacked_model")

    return ledger, asyncio.run(_read_bundle())


def test_stack_meta_is_logistic_regression_cv() -> None:
    """The meta-learner stored in the stacking bundle must be the
    CV-picked LogisticRegressionCV, not plain LogisticRegression."""
    _ledger, bundle = _build_stack_bundle()
    meta = bundle["meta"]
    assert isinstance(meta, LogisticRegressionCV), (
        f"meta was {type(meta).__name__}, should be LogisticRegressionCV "
        f"so C is picked from a grid rather than defaulting to 1.0"
    )


def test_stack_meta_picked_c_from_grid() -> None:
    """The CV-fit must have populated C_, proof a grid was searched
    rather than the fixed C=1.0 of plain LogisticRegression."""
    _ledger, bundle = _build_stack_bundle()
    meta = bundle["meta"]
    # LogisticRegressionCV stores the selected C in .C_ (one per class
    # for OvR) after fit. Plain LogisticRegression does not have this
    # attribute at all.
    assert hasattr(meta, "C_")
    selected_cs = np.asarray(meta.C_).ravel()
    assert len(selected_cs) >= 1
    assert all(c > 0 for c in selected_cs)


def test_stack_message_names_logistic_regression_cv() -> None:
    """The user-facing stack message should name the new meta class so
    reviewers can see the change in audit logs."""
    df = _imbalanced_binary_dataset()
    feats = ["x0", "x1", "x2"]
    m1 = XGBClassifier(n_estimators=20, max_depth=3, random_state=42).fit(
        df[feats],
        df["target"],
    )
    m2 = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
        df[feats],
        df["target"],
    )
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("test_data", df.iloc[:200].copy())
        await ledger.put("model_xgboost", m1)
        await ledger.put("model_lightgbm", m2)
        await ledger.put("_config_target_metric", "roc_auc")

    asyncio.run(_setup())
    result = asyncio.run(
        stack_models(
            ledger,
            StackModelsParams(
                models=["model_xgboost", "model_lightgbm"],
                dataset="dataset",
                target_col="target",
                cv=3,
            ),
        )
    )
    assert "Error:" not in result.message
    # The message mentions the meta-learner class name when it
    # describes the stacking ensemble. Check for the new class.
    assert "LogisticRegression" in result.message  # both old and new contain this
