"""``LlmJudgeDecisionClient`` against the ``DecisionClient`` contract.

The chat model is the testkit's scripted LLM, answering every question it is
asked in the judge's format, so the contract checks the judge's request and
its reading of the reply with no network and no key.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from governor_core.ports.decisions import DecisionClient
from governor_testkit.contracts.decisions import DecisionClientContract

if TYPE_CHECKING:
    from tests.conftest import JudgeKit


class TestLlmJudgeDecisionClient(DecisionClientContract):
    @pytest.fixture
    def decision_client(self, kit: JudgeKit) -> DecisionClient:
        client, _ = kit.judge(*(kit.fitting() for _ in range(4)))
        return client
