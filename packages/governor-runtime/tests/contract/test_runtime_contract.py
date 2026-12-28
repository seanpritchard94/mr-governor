"""``ReferenceRuntime`` against the ``AgentRuntime`` contract."""

import pytest

from governor_core.events import EventBus
from governor_core.ports.model import ModelClient
from governor_core.ports.runtime import AgentRuntime
from governor_runtime.runtime import ReferenceRuntime
from governor_testkit.contracts.runtime import AgentLoopContract, RuntimeFactory, SessionOpener


def _reference(model: ModelClient, open_session: SessionOpener, bus: EventBus) -> AgentRuntime:
    return ReferenceRuntime(model, open_session, bus)


class TestReferenceRuntime(AgentLoopContract):
    @pytest.fixture
    def build_runtime(self) -> RuntimeFactory:
        return _reference
