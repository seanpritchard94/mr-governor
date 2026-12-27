"""Tests for ``restore_unresampled_split`` and the Tuning-entry hook.

Motivation: the 2026-05-28-22:23 s6e5 run reached Tuning with a
random_oversample'd train_data in the ledger. stack_models refused
("OOF folds would contain duplicated minority rows"), blend_models
refused on a schema mismatch, optuna_search ran on the resampled
folds and overfit by 0.012 from CV to holdout. The agent locally-
rational FE move ("call resample as the last step", driven by the
fit_* stale-split warning) globally killed Tuning. Engine-side
cleanup at Modeling → Tuning success transitions sidesteps the
trade-off.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pandas as pd

from governor_ds_tools.results import ToolResult
from governor_ds_tools.schemas import RestoreUnresampledSplitParams
from governor_ds_tools.tools.feature_eng import (
    restore_unresampled_split,
)
from governor_mcp_kit.ledger import StateLedger


def _ledger(**objs: Any) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        for k, v in objs.items():
            await ledger.put(k, v)

    asyncio.run(_put())
    return ledger


def _run(ledger: StateLedger) -> ToolResult:
    return asyncio.run(
        restore_unresampled_split(ledger, RestoreUnresampledSplitParams()),
    )


def _get(ledger: StateLedger, key: str) -> Any:  # Any: ledger values are untyped
    return asyncio.run(ledger.get(key))


# ---------------------------------------------------------------------------
# Happy path: resampled state present, cleanup clears it.
# ---------------------------------------------------------------------------


def test_clears_resample_config_and_split_keys() -> None:
    train = pd.DataFrame({"x": [1, 2, 3, 4], "y": [0, 1, 0, 1]})
    test = pd.DataFrame({"x": [5, 6], "y": [0, 1]})
    ledger = _ledger(
        _config_resampled={
            "method": "random_oversample",
            "target_col": "y",
            "source_dataset": "dataset",
            "train_rows_before": 4,
            "train_rows_after": 4,
        },
        train_data=train,
        test_data=test,
    )

    result = _run(ledger)
    msg = result.message or ""
    assert "Restored unresampled state" in msg
    assert "random_oversample" in msg

    # _config_resampled cleared to None (the established clear-pattern
    # in this codebase, there's no ledger.delete).
    assert _get(ledger, "_config_resampled") is None
    # train_data and test_data cleared so the next fit_* will draw
    # a fresh non-oversampled split.
    assert _get(ledger, "train_data") is None
    assert _get(ledger, "test_data") is None


# ---------------------------------------------------------------------------
# Idempotency: no resample state → no-op (safe to call always).
# ---------------------------------------------------------------------------


def test_idempotent_when_no_resample_live() -> None:
    # No _config_resampled key, no train_data, no test_data.
    ledger = _ledger()
    result = _run(ledger)
    msg = result.message or ""
    assert "No resample state to restore" in msg


def test_idempotent_when_config_already_cleared() -> None:
    # _config_resampled was set then cleared to None, same shape as
    # post-cleanup state. Calling again should be a no-op rather than
    # clobbering anything else.
    train = pd.DataFrame({"x": [1, 2], "y": [0, 1]})
    ledger = _ledger(_config_resampled=None, train_data=train)
    result = _run(ledger)
    assert "No resample state to restore" in (result.message or "")
    # train_data left intact, the cleanup only clears state under
    # the resample lifecycle, not arbitrary leftover frames.
    survived = _get(ledger, "train_data")
    assert isinstance(survived, pd.DataFrame)
    assert len(survived) == 2


# ---------------------------------------------------------------------------
# Engine hook is covered by the integration path; here we just verify
# the engine code can reach the tool by name through the MCP dispatch
# table, that catches registration regressions.
# ---------------------------------------------------------------------------


def test_tool_is_registered_engine_only() -> None:
    from governor_ds_tools.registry import TOOLS_BY_NAME, Mode
    from governor_ds_tools.tools.feature_eng import restore_unresampled_split

    tool = TOOLS_BY_NAME["restore_unresampled_split"]
    assert tool.fn is restore_unresampled_split
    assert tool.params is RestoreUnresampledSplitParams
    assert tool.mode is Mode.ENGINE
    assert tool.description
