"""Regression test: ``early_stopping_rounds`` must work whether the caller
passes it as the top-level field or packs it inside ``params``.

Both XGBoost and LightGBM accept the argument in their library-level
``params`` dict (the one we forward into the model constructor). When it
landed there, the fit_* tool previously:
  1. merged it into model_params,
  2. passed that to the constructor (model now has early stopping set),
  3. checked ``params.early_stopping_rounds`` for the top-level field,
  4. saw None, skipped the eval_set setup,
  5. called ``model.fit(X, y)`` with no validation set,
  6. got an error: "For early stopping, at least one dataset and eval
     metric is required for evaluation" (LightGBM) or
     "Must have at least 1 validation dataset for early stopping"
     (XGBoost).

Run 2026-04-18-20-21-10 hit this exact pattern on both libraries. The
hoist helper pulls early_stopping_rounds out of the nested dict so the
fit_* tool sees it consistently and attaches the eval_set regardless of
where the caller declared it.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import (
    FitCatboostParams,
    FitLightgbmParams,
    FitXgboostParams,
)
from governor_ds_tools.tools._helpers import hoist_early_stopping_rounds
from governor_ds_tools.tools.classification import (
    fit_catboost,
    fit_lightgbm,
    fit_xgboost,
)
from governor_mcp_kit.ledger import StateLedger

# ---------------------------------------------------------------------------
# Hoist helper, unit-level behaviour
# ---------------------------------------------------------------------------


class TestHoistHelper:
    def test_top_level_wins_and_nested_is_removed(self) -> None:
        cleaned, es = hoist_early_stopping_rounds(
            user_params={"early_stopping_rounds": 10, "max_depth": 5},
            top_level=50,
        )
        assert es == 50
        assert "early_stopping_rounds" not in cleaned
        assert cleaned == {"max_depth": 5}

    def test_nested_is_hoisted_when_top_level_missing(self) -> None:
        cleaned, es = hoist_early_stopping_rounds(
            user_params={"early_stopping_rounds": 25, "n_estimators": 1000},
            top_level=None,
        )
        assert es == 25
        assert "early_stopping_rounds" not in cleaned
        assert cleaned == {"n_estimators": 1000}

    def test_neither_set_returns_none(self) -> None:
        cleaned, es = hoist_early_stopping_rounds({"max_depth": 5}, top_level=None)
        assert es is None
        assert cleaned == {"max_depth": 5}

    def test_none_user_params_is_empty_dict(self) -> None:
        cleaned, es = hoist_early_stopping_rounds(None, top_level=None)
        assert es is None
        assert cleaned == {}

    def test_non_integer_nested_value_is_dropped_gracefully(self) -> None:
        # Garbage value shouldn't crash the fit; it just means no early stop.
        cleaned, es = hoist_early_stopping_rounds(
            {"early_stopping_rounds": "not a number"},
            top_level=None,
        )
        assert es is None
        assert "early_stopping_rounds" not in cleaned

    def test_caller_owns_user_params_dict(self) -> None:
        """The helper must return a copy, mutating the caller's dict would
        be a spooky-action-at-a-distance bug that's hard to debug."""
        original = {"early_stopping_rounds": 10, "max_depth": 5}
        cleaned, _es = hoist_early_stopping_rounds(original, top_level=None)
        assert original == {"early_stopping_rounds": 10, "max_depth": 5}
        assert cleaned == {"max_depth": 5}


# ---------------------------------------------------------------------------
# End-to-end, both failure shapes from the 2026-04-18-20-21-10 run
# ---------------------------------------------------------------------------


def _simple_classification_dataset(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    return pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "x3": x[:, 2], "target": y})


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_put())
    return ledger


@pytest.mark.parametrize("location", ["top_level", "nested"])
def test_fit_xgboost_early_stopping_works_in_either_location(
    location: str,
) -> None:
    """Before the fix, location='nested' failed with
    'Must have at least 1 validation dataset for early stopping.'"""
    df = _simple_classification_dataset()
    ledger = _ledger_with(df)
    if location == "top_level":
        call = FitXgboostParams(
            dataset="dataset",
            target_col="target",
            early_stopping_rounds=5,
        )
    else:
        call = FitXgboostParams(
            dataset="dataset",
            target_col="target",
            params={"early_stopping_rounds": 5, "n_estimators": 20},
        )
    result = asyncio.run(fit_xgboost(ledger, call))
    # Training must succeed, no ValueError, no "Error:" leak in the message.
    assert "Error" not in result.message
    assert "early_stopping=5" in result.message


@pytest.mark.parametrize("location", ["top_level", "nested"])
def test_fit_lightgbm_early_stopping_works_in_either_location(
    location: str,
) -> None:
    """Before the fix, location='nested' failed with
    'For early stopping, at least one dataset and eval metric is required
    for evaluation.'"""
    df = _simple_classification_dataset()
    ledger = _ledger_with(df)
    if location == "top_level":
        call = FitLightgbmParams(
            dataset="dataset",
            target_col="target",
            early_stopping_rounds=5,
        )
    else:
        call = FitLightgbmParams(
            dataset="dataset",
            target_col="target",
            params={"early_stopping_rounds": 5, "n_estimators": 20},
        )
    result = asyncio.run(fit_lightgbm(ledger, call))
    assert "Error" not in result.message
    assert "early_stopping=5" in result.message


@pytest.mark.parametrize("location", ["top_level", "nested"])
def test_fit_catboost_early_stopping_works_in_either_location(
    location: str,
) -> None:
    df = _simple_classification_dataset()
    ledger = _ledger_with(df)
    if location == "top_level":
        call = FitCatboostParams(
            dataset="dataset",
            target_col="target",
            early_stopping_rounds=5,
        )
    else:
        call = FitCatboostParams(
            dataset="dataset",
            target_col="target",
            params={"early_stopping_rounds": 5, "iterations": 20},
        )
    result = asyncio.run(fit_catboost(ledger, call))
    assert "Error" not in result.message
    assert "early_stopping=5" in result.message
