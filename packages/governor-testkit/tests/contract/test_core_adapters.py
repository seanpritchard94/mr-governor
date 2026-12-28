"""Every contract suite against the core's null and stub adapters (plan 0.6, Phase 0 exit).

The core cannot import the testkit, so its adapters' contract runs live here.
"""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import pytest

from governor_core.engine.outbox import InMemoryOutbox, MemoryOutbox
from governor_core.engine.profile import EngineProfile
from governor_core.engine_policy import NullEnginePolicy
from governor_core.lifecycle import parse_lifecycle
from governor_core.memory_migration import CompositeMemoryStore, ReadFrom
from governor_core.policy.catalog import ToolCatalog
from governor_core.ports.call_log import CallLog, CallRecord, InMemoryCallLog
from governor_core.ports.credentials import CredentialIssuer, StubCredentialIssuer
from governor_core.ports.decisions import (
    DecisionClient,
    Distribution,
    Probability,
    StubDecisionClient,
)
from governor_core.ports.domain import DomainPack, StubDomainPack
from governor_core.ports.guard import Allow, Guard, StubGuard
from governor_core.ports.launcher import StubToolServerLauncher, ToolServerLauncher
from governor_core.ports.memory import MemoryStore, NullMemoryStore
from governor_core.ports.model import ModelClient, ModelResponse, StopReason, StubModelClient
from governor_core.ports.monitor import Monitor, NoopMonitor
from governor_core.ports.policy_compiler import PolicyCompiler, StubPolicyCompiler
from governor_core.ports.run_store import InMemoryRunStore, RunStore
from governor_core.ports.runtime import AgentRuntime, PhaseOutcome, StubAgentRuntime
from governor_core.ports.tools import StubToolSession, ToolSession
from governor_core.types.messages import Message, Role, Section, Source, ToolUseBlock
from governor_core.types.tools import ToolCall, ToolSpec
from governor_testkit.contracts.call_log import CallLogContract, MakeCallLog
from governor_testkit.contracts.credentials import CredentialIssuerContract
from governor_testkit.contracts.decisions import CONTRACT_QUESTIONS, DecisionClientContract
from governor_testkit.contracts.domain import DomainPackContract
from governor_testkit.contracts.guard import GuardContract
from governor_testkit.contracts.launcher import ToolServerLauncherContract
from governor_testkit.contracts.memory import MemoryStoreContract, RefusingMemoryStoreContract
from governor_testkit.contracts.model import CONTRACT_TOOL, ModelClientContract
from governor_testkit.contracts.monitor import MonitorContract
from governor_testkit.contracts.outbox import MemoryOutboxContract
from governor_testkit.contracts.policy_compiler import PolicyCompilerContract
from governor_testkit.contracts.run_store import RunStoreContract
from governor_testkit.contracts.runtime import AgentRuntimeContract
from governor_testkit.contracts.tools import (
    ECHO,
    FAIL,
    SLOW,
    OpenSession,
    ToolSessionContract,
    stub_results,
)
from governor_testkit.memory import InMemoryMemoryStore

# A goal role and an engine role, so the domain contract exercises expansion.
CONTRACT_LIFECYCLE = """
domain: contract_v1
initial_phase: Work
model_tiers: [standard]
default_model_tier: standard
roles:
  contract.work: { tools: ["$goal.work_tools", contract/echo] }
  contract.engine: { kind: engine, tools: [contract/seed_config] }
phases:
  - id: Work
    role: contract.work
    prompt: prompts/work.txt
    transitions:
      - { "on": success, target: null }
domain_config: {}
"""


def _text_response(text: str = "hello") -> ModelResponse:
    return ModelResponse(
        message=Message(role=Role.ASSISTANT, content=(Section(text=text, source=Source.MODEL),)),
        stop_reason=StopReason.END_TURN,
        model="contract-model",
    )


class TestNoopMonitor(MonitorContract):
    @pytest.fixture
    def monitor(self) -> Monitor:
        return NoopMonitor()


class TestStubModelClient(ModelClientContract):
    @pytest.fixture
    def text_client(self) -> ModelClient:
        return StubModelClient([_text_response() for _ in range(3)])

    @pytest.fixture
    def tool_client(self) -> ModelClient:
        call = ToolCall(id="call-1", name=CONTRACT_TOOL.name, arguments={"text": "hello"})
        response = ModelResponse(
            message=Message(role=Role.ASSISTANT, content=(ToolUseBlock(call=call),)),
            stop_reason=StopReason.TOOL_USE,
            model="contract-model",
        )
        return StubModelClient([response])

    @pytest.fixture
    def failing_client(self) -> ModelClient:
        return StubModelClient([])


class TestStubToolSession(ToolSessionContract):
    @pytest.fixture
    def open_session(self) -> OpenSession:
        @asynccontextmanager
        async def open_stub() -> AsyncIterator[ToolSession]:
            specs = [ToolSpec(name=str(tool)) for tool in (ECHO, FAIL, SLOW)]
            yield StubToolSession(stub_results(), specs=specs)

        return open_stub


class TestStubAgentRuntime(AgentRuntimeContract):
    @pytest.fixture
    def runtime(self) -> AgentRuntime:
        return StubAgentRuntime(PhaseOutcome(trigger="success"))


class TestStubToolServerLauncher(ToolServerLauncherContract):
    @pytest.fixture
    def launcher(self) -> ToolServerLauncher:
        return StubToolServerLauncher()


class TestInMemoryRunStore(RunStoreContract):
    @pytest.fixture
    def run_store(self) -> RunStore:
        return InMemoryRunStore()


class TestStubCredentialIssuer(CredentialIssuerContract):
    @pytest.fixture
    def issuer(self) -> CredentialIssuer:
        return StubCredentialIssuer()


class TestStubPolicyCompiler(PolicyCompilerContract):
    @pytest.fixture
    def compiler(self) -> PolicyCompiler:
        return StubPolicyCompiler()


class TestInMemoryCallLog(CallLogContract):
    @pytest.fixture
    def make_call_log(self) -> MakeCallLog:
        def make(records: Sequence[CallRecord]) -> CallLog:
            log = InMemoryCallLog()
            for record in records:
                log.append(record)
            return log

        return make


class TestStubDecisionClient(DecisionClientContract):
    @pytest.fixture
    def decision_client(self) -> DecisionClient:
        passes, choice, score = CONTRACT_QUESTIONS
        return StubDecisionClient(
            {
                passes.name: Probability(question=passes.name, p=0.9),
                choice.name: Distribution(
                    question=choice.name, probabilities={"tuning": 0.25, "evaluation": 0.75}
                ),
                # The score question is left unscripted: the stub refuses it.
            }
        )


class TestNullMemoryStore(RefusingMemoryStoreContract):
    @pytest.fixture
    def memory_store(self) -> MemoryStore:
        return NullMemoryStore()


class TestCompositeMemoryStoreReadingThePrimary(MemoryStoreContract):
    @pytest.fixture
    def memory_store(self) -> MemoryStore:
        return CompositeMemoryStore(InMemoryMemoryStore(), InMemoryMemoryStore())


class TestCompositeMemoryStoreReadingTheSecondary(MemoryStoreContract):
    @pytest.fixture
    def memory_store(self) -> MemoryStore:
        return CompositeMemoryStore(
            InMemoryMemoryStore(), InMemoryMemoryStore(), read_from=ReadFrom.SECONDARY
        )


class TestStubGuard(GuardContract):
    @pytest.fixture
    def guard(self) -> Guard:
        return StubGuard(Allow())


def _stub_pack_catalog() -> ToolCatalog:
    return ToolCatalog.of(["contract/echo", "contract/fail"], engine_only=["contract/seed_config"])


class TestStubDomainPack(DomainPackContract):
    @pytest.fixture
    def domain_pack(self) -> DomainPack:
        return StubDomainPack(
            parse_lifecycle(CONTRACT_LIFECYCLE),
            policy=NullEnginePolicy(),
            goal_tools={"summary": {"work_tools": ("contract/fail",)}},
            profile=EngineProfile(
                tool_catalog=_stub_pack_catalog(), prompts={"prompts/work.txt": "Do the work."}
            ),
        )

    @pytest.fixture
    def tool_catalog(self) -> ToolCatalog:
        return _stub_pack_catalog()


class TestInMemoryOutbox(MemoryOutboxContract):
    @pytest.fixture
    def outbox(self) -> MemoryOutbox:
        return InMemoryOutbox()
