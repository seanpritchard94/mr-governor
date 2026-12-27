"""Tests for the ``_target_metric_ever_computed`` ledger flag.

calc_metrics flips the flag to True the first time it actually
evaluates the configured target metric. The flag stays False, and
flows up to summary.json, when the configured metric never landed in
the computed metrics dict (the 2026-05-17 F1 run's roc_auc scenario).
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from governor_ds_tools.schemas import CalcMetricsParams
from governor_ds_tools.tools.evaluation import calc_metrics
from governor_mcp_kit.ledger import StateLedger


def _trained_lr_setup(metric: str) -> StateLedger:
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    train_df = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y})
    test_df = train_df.iloc[:50].copy()

    model = LogisticRegression().fit(train_df[["x0", "x1", "x2"]], train_df["y"])

    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", train_df)
        await ledger.put("test_data", test_df)
        await ledger.put("model", model)
        await ledger.put("_config_target_metric", metric)

    asyncio.run(_setup())
    return ledger


@pytest.mark.parametrize("metric", ["accuracy", "balanced_accuracy", "f1"])
def test_flag_flips_true_when_target_is_in_report_set(metric: str) -> None:
    ledger = _trained_lr_setup(metric)
    result = asyncio.run(
        calc_metrics(
            ledger,
            CalcMetricsParams(model="model", target_col="y"),
        )
    )
    assert "Error:" not in result.message

    async def _read() -> object:
        return await ledger.get("_target_metric_ever_computed")

    assert asyncio.run(_read()) is True


def test_flag_stays_false_when_target_is_not_reportable() -> None:
    # ``pr_auc`` (precision-recall AUC) is a current example of a
    # metric compute_report_metrics doesn't emit. calc_metrics shows
    # N/A for it and the ever-computed flag must not flip, the engine
    # reads this flag to know whether the configured target ever
    # landed. (``roc_auc`` was the original example here; once it
    # joined the report-metric pipeline, this test moved to pr_auc.)
    ledger = _trained_lr_setup("pr_auc")
    result = asyncio.run(
        calc_metrics(
            ledger,
            CalcMetricsParams(model="model", target_col="y"),
        )
    )
    assert "Error:" not in result.message
    assert "N/A" in result.message

    async def _read() -> object:
        try:
            return await ledger.get("_target_metric_ever_computed")
        except KeyError:
            return False

    assert asyncio.run(_read()) is False
