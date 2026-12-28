"""``DecisionsApiClient`` against the ``DecisionClient`` contract.

The endpoint is an ``httpx2.MockTransport`` that answers like the Decisions
API through the gateway's LLM listener, so the contract checks the
translation into canonical types with no network and no key.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from governor_core.ports.decisions import DecisionClient
from governor_testkit.contracts.decisions import DecisionClientContract

if TYPE_CHECKING:
    from tests.conftest import FakeGateway


class TestDecisionsApiClient(DecisionClientContract):
    @pytest.fixture
    def decision_client(self, fake: FakeGateway) -> DecisionClient:
        return fake.client(fake.answering())
