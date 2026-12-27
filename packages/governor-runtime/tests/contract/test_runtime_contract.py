"""``ReferenceRuntime`` against the ``AgentRuntime`` contract."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from governor_core.events import EventBus
from governor_core.ports.runtime import AgentRuntime, PhaseSpec
from governor_core.ports.tools import StubToolSession, ToolSession
from governor_runtime.runtime import ReferenceRuntime
from governor_testkit.contracts.runtime import AgentRuntimeContract
from governor_testkit.contracts.tools import stub_results
from governor_testkit.scripted_llm import ScriptedModelClient, call, finish


@asynccontextmanager
async def _stub_session(spec: PhaseSpec) -> AsyncIterator[ToolSession]:
    yield StubToolSession(stub_results())


class TestReferenceRuntime(AgentRuntimeContract):
    @pytest.fixture
    def runtime(self) -> AgentRuntime:
        model = ScriptedModelClient([call("contract/echo", {"text": "hello"}), finish("success")])
        return ReferenceRuntime(model, _stub_session, EventBus())
