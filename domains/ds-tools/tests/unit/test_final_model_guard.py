"""Tests for the final_model calc_metrics guard.

``train_final_model`` retrains on 100% of the data. Scoring it on
``test_data`` then yields a memorization-score (~1.0) that both
misleads reviewers and defeats the leak detector by inflating the
Evaluation-phase floor. The guard refuses the comparison.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import (
    CalcMetricsParams,
    FitRandomForestParams,
    TrainFinalModelParams,
)
from governor_ds_tools.tools.classification import (
    fit_random_forest,
    train_final_model,
)
from governor_ds_tools.tools.evaluation import calc_metrics
from governor_mcp_kit.ledger import StateLedger


def _make_dataset(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    y = (x[:, 0] + 0.5 * x[:, 1] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return pd.DataFrame(
        {
            "x0": x[:, 0],
            "x1": x[:, 1],
            "x2": x[:, 2],
            "x3": x[:, 3],
            "target": y,
        }
    )


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_put())
    return ledger


def test_train_final_model_sets_sentinel_flag() -> None:
    """train_final_model must write _final_model_trained_on_all_rows=True
    alongside the model, so the guard can detect the condition."""
    df = _make_dataset()
    ledger = _ledger_with(df)
    asyncio.run(
        fit_random_forest(
            ledger,
            FitRandomForestParams(dataset="dataset", target_col="target"),
        )
    )
    result = asyncio.run(
        train_final_model(
            ledger,
            TrainFinalModelParams(dataset="dataset", target_col="target", model="model"),
        )
    )
    assert "Error:" not in result.message

    async def _flag() -> bool:
        return bool(await ledger.get("_final_model_trained_on_all_rows"))

    assert asyncio.run(_flag()) is True


def test_calc_metrics_refuses_final_model_on_test_data() -> None:
    """Scoring final_model against any test_data is a memorization
    check, not a generalisation estimate. The tool must refuse with
    a clear error pointing to cross_val or best_model."""
    df = _make_dataset()
    ledger = _ledger_with(df)
    asyncio.run(
        fit_random_forest(
            ledger,
            FitRandomForestParams(dataset="dataset", target_col="target"),
        )
    )
    asyncio.run(
        train_final_model(
            ledger,
            TrainFinalModelParams(dataset="dataset", target_col="target", model="model"),
        )
    )

    result = asyncio.run(
        calc_metrics(
            ledger,
            CalcMetricsParams(model="final_model", target_col="target"),
        )
    )
    assert "Error:" in result.message
    assert "final_model" in result.message
    assert "cross_val" in result.message or "best_model" in result.message


def test_calc_metrics_allows_final_model_when_flag_absent() -> None:
    """If the sentinel isn't set (e.g. someone put a model under the
    'final_model' key without using train_final_model), don't block
    the caller, the guard's purpose is specifically to catch the
    100%-retrained case."""
    df = _make_dataset()
    ledger = _ledger_with(df)
    asyncio.run(
        fit_random_forest(
            ledger,
            FitRandomForestParams(dataset="dataset", target_col="target"),
        )
    )

    async def _alias_model_as_final() -> None:
        m = await ledger.get("model")
        await ledger.put("final_model", m)
        # Deliberately do NOT set _final_model_trained_on_all_rows.

    asyncio.run(_alias_model_as_final())

    result = asyncio.run(
        calc_metrics(
            ledger,
            CalcMetricsParams(model="final_model", target_col="target"),
        )
    )
    # No sentinel → no refusal. Actually computes metrics.
    assert "Error:" not in result.message
    assert "balanced_accuracy" in result.message


def test_calc_metrics_against_best_model_unaffected() -> None:
    """Regression: the guard only fires on final_model, not other keys."""
    df = _make_dataset()
    ledger = _ledger_with(df)
    asyncio.run(
        fit_random_forest(
            ledger,
            FitRandomForestParams(dataset="dataset", target_col="target"),
        )
    )
    asyncio.run(
        train_final_model(
            ledger,
            TrainFinalModelParams(dataset="dataset", target_col="target", model="model"),
        )
    )
    # Sentinel is now set, but we're asking about best_model.
    result = asyncio.run(
        calc_metrics(
            ledger,
            CalcMetricsParams(model="best_model", target_col="target"),
        )
    )
    assert "Error:" not in result.message
    assert "balanced_accuracy" in result.message
