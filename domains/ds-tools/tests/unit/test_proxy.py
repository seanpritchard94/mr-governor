"""Tests for calling a tool function on a ledger (GOVERNOR's ``test_proxy.py``)."""

from __future__ import annotations

import asyncio

import pandas as pd
import pytest

from governor_ds_tools.schemas import GetStatsParams
from governor_ds_tools.tools.eda import get_stats
from governor_mcp_kit.ledger import StateLedger


@pytest.fixture
def ledger() -> StateLedger:
    return StateLedger()


def test_tool_with_valid_dataset(ledger: StateLedger) -> None:
    asyncio.run(ledger.put("ds", pd.DataFrame({"a": [1, 2, 3]})))
    result = asyncio.run(get_stats(ledger, GetStatsParams(dataset="ds")))
    assert "3 rows" in result.message


def test_tool_with_missing_dataset(ledger: StateLedger) -> None:
    with pytest.raises(KeyError):
        asyncio.run(get_stats(ledger, GetStatsParams(dataset="nonexistent")))
