"""``SafeKeyDecisionClient`` against the ``DecisionClient`` contract.

The contract's questions are named ``contract.<x>``, which the wrapped
client (a vendor with narrow keys, ``tests/conftest.py``) refuses, so the
suite passes only if the decorator renames them on the way in and back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from governor_core.ports.decisions import DecisionClient
from governor_decisions_keys.client import SafeKeyDecisionClient
from governor_testkit.contracts.decisions import DecisionClientContract

if TYPE_CHECKING:
    from tests.conftest import NarrowKeys


class TestSafeKeyDecisionClient(DecisionClientContract):
    @pytest.fixture
    def decision_client(self, narrow: NarrowKeys) -> DecisionClient:
        return SafeKeyDecisionClient(narrow)
