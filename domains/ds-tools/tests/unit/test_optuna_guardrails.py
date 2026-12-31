"""Guardrail tests for optuna_search param_overrides.

Regression for a tuning run that failed on both CatBoost and LightGBM
because the agent passed ``eval_metric="BalancedAccuracy"`` and
``metric="balanced_accuracy"`` as overrides. Those conflict with the
library's auto-inferred multiclass objective (CatBoost's BalancedAccuracy
is binary-only; LightGBM's balanced_accuracy isn't a valid native metric
name) and all three CV fits fail with cryptic errors. Optuna's trial
selection uses the sklearn ``scoring`` argument, these overrides change
nothing about what it optimizes, only what the model trains against
internally. Reject them.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pandas as pd
import pytest
import sklearn.model_selection

from governor_ds_tools.schemas import OptunaSearchParams
from governor_ds_tools.tools.classification import optuna_search
from governor_mcp_kit.ledger import StateLedger


def _make_ledger_with_small_dataset() -> StateLedger:
    ledger = StateLedger()
    # Small multiclass dataset so the tool reaches the override-validation
    # path without spending time on actual CV.
    df = pd.DataFrame(
        {
            "x1": list(range(30)),
            "x2": [i * 0.5 for i in range(30)],
            "y": [i % 3 for i in range(30)],
        }
    )

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("_config_target_metric", "balanced_accuracy")

    asyncio.run(_setup())
    return ledger


class TestForbiddenOverrides:
    def test_catboost_eval_metric_rejected(self) -> None:
        ledger = _make_ledger_with_small_dataset()
        params = OptunaSearchParams(
            dataset="dataset",
            target_col="y",
            model_type="catboost",
            n_trials=2,
            param_overrides={
                "auto_class_weights": "Balanced",
                "eval_metric": "BalancedAccuracy",  # binary-only in CatBoost
            },
        )
        result = asyncio.run(optuna_search(ledger, params))
        assert "Error:" in result.message
        assert "eval_metric" in result.message
        # The error should name the native metric for the library the agent
        # is using so the fix is obvious.
        assert "TotalF1" in result.message

    def test_lightgbm_metric_rejected(self) -> None:
        ledger = _make_ledger_with_small_dataset()
        params = OptunaSearchParams(
            dataset="dataset",
            target_col="y",
            model_type="lightgbm",
            n_trials=2,
            param_overrides={
                "class_weight": "balanced",
                "metric": "balanced_accuracy",  # not a valid LightGBM metric
            },
        )
        result = asyncio.run(optuna_search(ledger, params))
        assert "Error:" in result.message
        assert "'metric'" in result.message
        assert "multi_logloss" in result.message

    def test_xgboost_objective_rejected(self) -> None:
        ledger = _make_ledger_with_small_dataset()
        params = OptunaSearchParams(
            dataset="dataset",
            target_col="y",
            model_type="xgboost",
            n_trials=2,
            param_overrides={"objective": "binary:logistic"},
        )
        result = asyncio.run(optuna_search(ledger, params))
        assert "Error:" in result.message
        assert "objective" in result.message

    @pytest.mark.parametrize("model_type", ["xgboost", "lightgbm", "catboost"])
    def test_early_stopping_rounds_rejected(self, model_type: str) -> None:
        """early_stopping_rounds breaks cross_val_score, no eval_set per fold.

        Seen in the 2026-04-21 CLTV run: ``param_overrides={'random_state':
        42, 'early_stopping_rounds': 50}`` produced ``ValueError: Must have
        at least 1 validation dataset for early stopping`` inside xgboost's
        fit. The guard rejects the override with an actionable explanation.
        """
        ledger = _make_ledger_with_small_dataset()
        params = OptunaSearchParams(
            dataset="dataset",
            target_col="y",
            model_type=model_type,
            n_trials=2,
            param_overrides={"early_stopping_rounds": 50},
        )
        result = asyncio.run(optuna_search(ledger, params))
        assert "Error:" in result.message
        assert "early_stopping_rounds" in result.message
        # Error should explain why and point to the right alternative.
        assert "cross_val_score" in result.message
        assert "fit_" in result.message

    def test_catboost_rejects_xgboost_only_flag(self) -> None:
        """enable_categorical is an XGBoost flag; CatBoost raises TypeError
        if it's passed to __init__. The tool should catch it before that
        happens and explain the cross-library mixup."""
        ledger = _make_ledger_with_small_dataset()
        params = OptunaSearchParams(
            dataset="dataset",
            target_col="y",
            model_type="catboost",
            n_trials=2,
            param_overrides={
                "auto_class_weights": "Balanced",
                "random_seed": 42,
                "enable_categorical": False,  # XGBoost-only
            },
        )
        result = asyncio.run(optuna_search(ledger, params))
        assert "Error:" in result.message
        assert "enable_categorical" in result.message
        # Error should nudge the agent toward the right library.
        assert "XGBoost" in result.message or "xgboost" in result.message

    def test_benign_overrides_not_rejected(self) -> None:
        """Class weighting and random seeds must still pass through."""
        from governor_ds_tools.tools.classification import (
            _OPTUNA_FORBIDDEN_OVERRIDES,
        )

        # Just verify the forbidden sets don't contain things the agent
        # legitimately needs. This catches accidental over-restriction if
        # the set is ever expanded.
        for model_type in ("xgboost", "lightgbm", "catboost"):
            forbidden = _OPTUNA_FORBIDDEN_OVERRIDES[model_type]
            for benign in (
                "class_weight",
                "scale_pos_weight",
                "auto_class_weights",
                "random_state",
                "random_seed",
                "early_stopping_rounds",
                "enable_categorical",
            ):
                assert benign not in forbidden, (
                    f"{benign!r} should not be forbidden for {model_type}"
                )


class TestWallClockTimeout:
    """Bound a single optuna_search to the configured wall-clock budget.

    Regression for the 2026-05-26-14-37-01 F1 run: a single 60-trial
    LightGBM optuna_search burned 7,266s (2 hours) on a 100k-row
    subsample and never improved on the baseline. The timeout
    parameter caps the study (default 30 minutes), and the result
    message must surface "stopped on the timeout after N of M trials"
    so the agent can decide whether to raise the budget.
    """

    def test_default_timeout_constant_is_thirty_minutes(self) -> None:
        from governor_ds_tools.tools.classification import (
            _DEFAULT_OPTUNA_TIMEOUT_S,
        )

        # 30 minutes, every optuna_search in the 2026-06-11 s6e5 run
        # (350k rows) timed out mid-search at the old 600s default, so
        # the search never converged. 1800s gives 300k+-row studies
        # room for 20-30 trials while still bounding a bad search.
        assert _DEFAULT_OPTUNA_TIMEOUT_S == 1800

    def test_schema_default_is_none(self) -> None:
        """``None`` means "use the workflow default", callers that don't
        set timeout_seconds get the 1800s cap automatically."""
        p = OptunaSearchParams(
            dataset="dataset",
            target_col="y",
            model_type="lightgbm",
        )
        assert p.timeout_seconds is None

    def test_timeout_zero_stops_search_immediately(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Passing a tiny timeout proves the budget is being honored end-
        to-end: the study should stop, the message should call out the
        timeout, and the trial count should be below the requested n."""
        # Make every trial take 0.6s, so the 1s budget stops the study
        # after two trials however fast the machine is. Without this the
        # test depended on the runner: a fast one finished all 50 trials
        # on 30 rows inside the second.
        real_cv_score = sklearn.model_selection.cross_val_score

        def slow_cv_score(*args: Any, **kwargs: Any) -> Any:  # Any: sklearn's own signature
            time.sleep(0.6)
            return real_cv_score(*args, **kwargs)

        monkeypatch.setattr(sklearn.model_selection, "cross_val_score", slow_cv_score)
        ledger = _make_ledger_with_small_dataset()
        params = OptunaSearchParams(
            dataset="dataset",
            target_col="y",
            model_type="lightgbm",
            n_trials=50,
            # Optuna's wall-clock timer is checked between trials, so the
            # study stops once a finished trial passes the budget.
            timeout_seconds=1,
        )
        result = asyncio.run(optuna_search(ledger, params))
        # Tool didn't error out; it surfaced the timeout note.
        assert "Error:" not in result.message
        assert "stopped on the 1s timeout" in result.message
        assert "of 50 trials" in result.message
        assert "Raise `timeout_seconds`" in result.message

    def test_message_omits_timeout_note_when_search_completes(self) -> None:
        """When all requested trials run inside the budget, no timeout
        text leaks into the result. Tiny n_trials + large timeout makes
        the search finish cleanly."""
        ledger = _make_ledger_with_small_dataset()
        params = OptunaSearchParams(
            dataset="dataset",
            target_col="y",
            model_type="lightgbm",
            n_trials=2,
            timeout_seconds=600,
        )
        result = asyncio.run(optuna_search(ledger, params))
        assert "Error:" not in result.message
        assert "stopped on the" not in result.message
        assert "Optuna search complete (2 trials" in result.message
