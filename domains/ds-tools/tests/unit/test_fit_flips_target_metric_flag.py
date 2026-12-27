"""Tests that fit_* sets ``_target_metric_ever_computed`` when it
successfully scores the configured target metric.

Before this fix, only calc_metrics flipped the flag. The 2026-05-20
F1 pit-stop run kept hitting calc_metrics failures (LightGBM column-
name sanitization) so the flag stayed False, even though fit_lightgbm
was producing valid roc_auc scores all along. The engine's early-
backtrack guard then read the flag as "metric never landed" and forced
4 spurious FE↔Modeling backtracks. The flip in
``record_fit_as_best_if_better`` closes that gap so the guard reflects
reality.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import FitLightgbmParams, ResampleParams
from governor_ds_tools.tools.classification import fit_lightgbm
from governor_ds_tools.tools.feature_eng import resample
from governor_mcp_kit.ledger import StateLedger


def _imbalanced_binary_dataset(n: int = 800, minority_frac: float = 0.2) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_pos = int(n * minority_frac)
    y = np.concatenate([np.ones(n_pos), np.zeros(n - n_pos)]).astype(int)
    rng.shuffle(y)
    x = rng.normal(size=(n, 3)) + y[:, None] * 0.5
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "target": y})


def _ledger_with(df: pd.DataFrame, metric: str) -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("_config_target_metric", metric)

    asyncio.run(_setup())
    return ledger


def _read_flag(ledger: StateLedger) -> object:
    async def _get() -> object:
        try:
            return await ledger.get("_target_metric_ever_computed")
        except KeyError:
            return False

    return asyncio.run(_get())


def test_flag_flips_true_after_fit_when_target_is_roc_auc() -> None:
    df = _imbalanced_binary_dataset()
    ledger = _ledger_with(df, metric="roc_auc")
    # Resample to establish a train/test split (the same way the
    # workflow does in FE).
    asyncio.run(
        resample(
            ledger,
            ResampleParams(
                dataset="dataset",
                target_col="target",
                method="random_oversample",
                override_size_gate=True,
            ),
        )
    )
    assert _read_flag(ledger) is False  # not yet, only the fit will flip it

    result = asyncio.run(
        fit_lightgbm(
            ledger,
            FitLightgbmParams(
                dataset="dataset",
                target_col="target",
                params={"n_estimators": 20, "verbose": -1, "random_state": 42},
            ),
        )
    )
    assert "Error:" not in result.message
    assert _read_flag(ledger) is True


def test_flag_flips_true_when_target_is_balanced_accuracy() -> None:
    df = _imbalanced_binary_dataset()
    ledger = _ledger_with(df, metric="balanced_accuracy")
    asyncio.run(
        resample(
            ledger,
            ResampleParams(
                dataset="dataset",
                target_col="target",
                method="random_oversample",
                override_size_gate=True,
            ),
        )
    )
    asyncio.run(
        fit_lightgbm(
            ledger,
            FitLightgbmParams(
                dataset="dataset",
                target_col="target",
                params={"n_estimators": 20, "verbose": -1, "random_state": 42},
            ),
        )
    )
    assert _read_flag(ledger) is True


def test_flag_stays_false_when_target_is_unsupported() -> None:
    # ``pr_auc`` isn't in compute_report_metrics, the resolved winning
    # metric falls back to accuracy. The flag must NOT flip because the
    # configured target was never computed.
    df = _imbalanced_binary_dataset()
    ledger = _ledger_with(df, metric="pr_auc")
    asyncio.run(
        resample(
            ledger,
            ResampleParams(
                dataset="dataset",
                target_col="target",
                method="random_oversample",
                override_size_gate=True,
            ),
        )
    )
    asyncio.run(
        fit_lightgbm(
            ledger,
            FitLightgbmParams(
                dataset="dataset",
                target_col="target",
                params={"n_estimators": 20, "verbose": -1, "random_state": 42},
            ),
        )
    )
    assert _read_flag(ledger) is False
