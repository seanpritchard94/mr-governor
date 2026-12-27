"""Regression test for the CatBoost-clone failure in optuna_search /
grid_search.

The 2026-05-23-18-33 F1 run wasted two ``optuna_search(catboost, n_trials=60)``
calls (~4 minutes each) returning::

    Error: RuntimeError: Cannot clone object
      CatBoostClassifier(..., cat_features=['Driver', 'Race'], ...)

sklearn's ``cross_val_score`` (used inside optuna's objective) and
``GridSearchCV`` (used inside grid_search) call ``sklearn.base.clone()``
for each fold and for the post-CV refit. ``clone()`` enforces a
get_params/set_params round-trip that CatBoost violates when
``cat_features`` is passed to the constructor, CatBoost stashes it
internally during fit, so the second get_params doesn't match.

The fix routes ``cat_features`` via ``.fit(X, y, cat_features=...)``
(or sklearn's ``cross_val_score(params={'cat_features': ...})``)
instead of the constructor. Both code paths must work end-to-end on
a small synthetic dataset.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import GridSearchParams, OptunaSearchParams
from governor_ds_tools.tools.classification import (
    grid_search,
    optuna_search,
)
from governor_mcp_kit.ledger import StateLedger


def _ledger_with_cat_dataset() -> StateLedger:
    """Tiny synthetic dataset with a ``category``-dtype column so the
    server's ``categorical_column_names`` helper detects it and the
    optuna / grid_search code paths exercise the cat_features routing.
    """
    rng = np.random.default_rng(0)
    n = 240
    df = pd.DataFrame(
        {
            "x0": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "Driver": pd.Categorical(rng.choice(["A", "B", "C", "D"], n)),
            "Race": pd.Categorical(rng.choice(["R1", "R2"], n)),
            # Target: weak signal so models converge fast but learn something.
            "target": (rng.normal(0, 1, n) > 0).astype(int),
        }
    )

    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("_config_target_metric", "roc_auc")
        await ledger.put("_config_target_metric_supported", True)
        await ledger.put("_config_report_metrics", ["roc_auc", "accuracy"])

    asyncio.run(_setup())
    return ledger


class TestOptunaSearchCatBoost:
    def test_optuna_catboost_does_not_clone_fail(self) -> None:
        """The minimal repro from the 2026-05-23-18-33 audit. Before
        the fix, this trips ``RuntimeError: Cannot clone object`` on
        the first trial. After the fix, the search completes with a
        real CV score."""
        ledger = _ledger_with_cat_dataset()
        result = asyncio.run(
            optuna_search(
                ledger,
                OptunaSearchParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="catboost",
                    # 3 trials is enough to exercise the per-trial CV +
                    # post-search refit paths without dragging the test out.
                    n_trials=3,
                ),
            )
        )
        # The bug surfaced as 'Error: RuntimeError: Cannot clone object'
        # in the result.message. After the fix, no error.
        assert "Cannot clone" not in result.message
        assert "Error" not in result.message
        # Result text confirms a successful search.
        assert "Optuna search complete" in result.message


class TestGridSearchCatBoost:
    def test_grid_search_catboost_does_not_clone_fail(self) -> None:
        """sklearn.GridSearchCV also clones the base estimator per
        fold and again for the post-CV refit. The same constructor-
        roundtrip rule applies; the fix routes cat_features through
        ``gs.fit(..., cat_features=[...])``."""
        ledger = _ledger_with_cat_dataset()
        result = asyncio.run(
            grid_search(
                ledger,
                GridSearchParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="catboost",
                    # Tiny explicit grid so the test runs fast.
                    param_grid={"depth": [3, 4], "iterations": [20]},
                ),
            )
        )
        assert "Cannot clone" not in result.message
        assert "Error" not in result.message
        # Result confirms a successful GridSearchCV completion.
        assert "GridSearchCV (catboost) complete" in result.message
