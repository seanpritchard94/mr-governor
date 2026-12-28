"""Every contract suite against the testkit's own fakes, so a test that uses a
fake relies only on behaviour a real adapter must also have."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta

import pytest

from governor_core.policy import PolicyModel, Role, RoleKind
from governor_core.ports.call_log import CallLog, CallRecord
from governor_core.ports.credentials import CredentialIssuer, TokenRequest
from governor_core.ports.decisions import DecisionClient
from governor_core.ports.memory import MemoryStore
from governor_core.ports.model import ModelClient
from governor_core.ports.monitor import Monitor
from governor_core.ports.run_store import RunStore
from governor_core.ports.tools import ToolSession
from governor_testkit.contracts.call_log import CallLogContract, MakeCallLog
from governor_testkit.contracts.credentials import CredentialIssuerContract
from governor_testkit.contracts.decisions import CONTRACT_QUESTIONS, DecisionClientContract
from governor_testkit.contracts.memory import MemoryExportContract, MemoryStoreContract
from governor_testkit.contracts.model import CONTRACT_TOOL, ModelClientContract
from governor_testkit.contracts.monitor import MonitorContract
from governor_testkit.contracts.run_store import RunStoreContract
from governor_testkit.contracts.tools import (
    CONTRACT_ROLE,
    DENIED,
    GRANTED,
    OpenSession,
    ToolSessionContract,
)
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.decisions import ScriptedDecisionClient
from governor_testkit.gateway import FakeGateway
from governor_testkit.memory import InMemoryMemoryStore
from governor_testkit.monitor import InMemoryMonitor
from governor_testkit.sample_server import SAMPLE_TARGET, sample_server
from governor_testkit.scripted_llm import ScriptedModelClient, call, say
from governor_testkit.stores import FakeCallLog, FakeRunStore


class TestInMemoryMonitor(MonitorContract):
    @pytest.fixture
    def monitor(self) -> Monitor:
        return InMemoryMonitor()


class TestScriptedModelClient(ModelClientContract):
    @pytest.fixture
    def text_client(self) -> ModelClient:
        return ScriptedModelClient([say("hello")] * 3)

    @pytest.fixture
    def tool_client(self) -> ModelClient:
        return ScriptedModelClient([call(CONTRACT_TOOL.name, {"text": "hello"})])

    @pytest.fixture
    def failing_client(self) -> ModelClient:
        return ScriptedModelClient([])


class TestFakeGateway(ToolSessionContract):
    """The fake gateway, serving the sample MCP server, through a minted token."""

    @pytest.fixture
    def open_session(self) -> OpenSession:
        role = Role(name=CONTRACT_ROLE, kind=RoleKind.AGENT, tools=GRANTED)
        policy = PolicyModel(roles={role.name: role}, catalog=GRANTED | {DENIED})
        issuer = FakeCredentialIssuer()
        gateway = FakeGateway(policy, issuer=issuer)
        gateway.mount(SAMPLE_TARGET, sample_server(), run_id="contract-run")

        @asynccontextmanager
        async def open_fake() -> AsyncIterator[ToolSession]:
            token = await issuer.mint(
                TokenRequest(
                    run_id="contract-run",
                    sub="contract-run/phase-0",
                    role=CONTRACT_ROLE,
                    audience=("mcp-gateway",),
                    ttl=timedelta(minutes=5),
                )
            )
            async with gateway.session(token.token) as session:
                yield session

        return open_fake


class TestFakeRunStore(RunStoreContract):
    @pytest.fixture
    def run_store(self) -> RunStore:
        return FakeRunStore()


class TestFakeCredentialIssuer(CredentialIssuerContract):
    @pytest.fixture
    def issuer(self) -> CredentialIssuer:
        return FakeCredentialIssuer()


class TestFakeCallLog(CallLogContract):
    @pytest.fixture
    def make_call_log(self) -> MakeCallLog:
        def make(records: Sequence[CallRecord]) -> CallLog:
            return FakeCallLog(records)

        return make


class TestScriptedDecisionClient(DecisionClientContract):
    @pytest.fixture
    def decision_client(self) -> DecisionClient:
        passes, choice, score = CONTRACT_QUESTIONS
        return ScriptedDecisionClient(
            {
                passes.name: 0.8,
                choice.name: {"tuning": 0.4, "evaluation": 0.6},
                score.name: {"poor": 0.1, "fair": 0.2, "good": 0.7},
            },
            strict=True,
        )


class TestInMemoryMemoryStore(MemoryStoreContract, MemoryExportContract):
    @pytest.fixture
    def memory_store(self) -> MemoryStore:
        return InMemoryMemoryStore()
