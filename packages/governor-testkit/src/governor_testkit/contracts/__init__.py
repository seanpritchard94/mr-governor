"""A contract suite for every port (CLAUDE.md, Testing: passing it is the definition of a correct adapter).

Each suite is a base class with fixtures to override. An adapter package
runs one against its adapter from its ``tests/contract/`` directory::

    from governor_testkit.contracts.monitor import MonitorContract

    class TestPhoenixMonitor(MonitorContract):
        @pytest.fixture
        def monitor(self) -> Monitor:
            return PhoenixMonitor(...)

The class name must start with ``Test`` for pytest to collect it; the base
classes do not, so importing one runs nothing by itself. Tests under
``tests/contract/`` are marked ``contract`` and run in their own pass
(``make test-contract``), and every adapter package must have one
(``scripts/workspace.py contract-suites``).

:data:`CONTRACTS` maps each port's name to its suite.
"""

from governor_testkit.contracts.call_log import CallLogContract
from governor_testkit.contracts.credentials import CredentialIssuerContract
from governor_testkit.contracts.decisions import DecisionClientContract
from governor_testkit.contracts.domain import DomainPackContract
from governor_testkit.contracts.guard import GuardContract
from governor_testkit.contracts.launcher import ToolServerLauncherContract
from governor_testkit.contracts.memory import (
    MemoryExportContract,
    MemoryStoreContract,
    RefusingMemoryStoreContract,
)
from governor_testkit.contracts.model import ModelClientContract
from governor_testkit.contracts.monitor import MonitorContract
from governor_testkit.contracts.policy_compiler import PolicyCompilerContract
from governor_testkit.contracts.run_store import RunStoreContract
from governor_testkit.contracts.runtime import AgentLoopContract, AgentRuntimeContract
from governor_testkit.contracts.tools import ToolSessionContract

__all__ = [
    "CONTRACTS",
    "AgentLoopContract",
    "AgentRuntimeContract",
    "CallLogContract",
    "CredentialIssuerContract",
    "DecisionClientContract",
    "DomainPackContract",
    "GuardContract",
    "MemoryExportContract",
    "MemoryStoreContract",
    "ModelClientContract",
    "MonitorContract",
    "PolicyCompilerContract",
    "RefusingMemoryStoreContract",
    "RunStoreContract",
    "ToolServerLauncherContract",
    "ToolSessionContract",
]

CONTRACTS: dict[str, type] = {
    "agent_runtime": AgentRuntimeContract,  # a runtime with a model loop runs AgentLoopContract
    "model": ModelClientContract,
    "tool_session": ToolSessionContract,
    "tool_server_launcher": ToolServerLauncherContract,
    "run_store": RunStoreContract,
    "credential_issuer": CredentialIssuerContract,
    "policy_compiler": PolicyCompilerContract,
    "call_log": CallLogContract,
    "decisions": DecisionClientContract,
    "memory": MemoryStoreContract,  # the null store runs RefusingMemoryStoreContract
    "guard": GuardContract,
    "monitor": MonitorContract,
    "domain": DomainPackContract,
}
"""Port name (``Port.name``) to its contract suite, in architecture section 6's order."""
