"""``PromptGuardClient`` against the ``DecisionClient`` contract.

The contract's questions are not injection predicates, so every answer is a
refusal, which the contract allows; a second client is configured to answer
the contract's predicate, so the probability path is checked too.
"""

from __future__ import annotations

import pytest

from governor_core.ports.decisions import DecisionClient
from governor_guard_promptguard.client import PromptGuardClient
from governor_testkit.contracts.decisions import DecisionClientContract


class FixedScorer:
    def score(self, text: str) -> float:
        return 0.25


class TestPromptGuardRefusingOthers(DecisionClientContract):
    @pytest.fixture
    def decision_client(self) -> DecisionClient:
        return PromptGuardClient(FixedScorer())


class TestPromptGuardAnsweringAPredicate(DecisionClientContract):
    @pytest.fixture
    def decision_client(self) -> DecisionClient:
        return PromptGuardClient(FixedScorer(), questions=("contract.passes",))
