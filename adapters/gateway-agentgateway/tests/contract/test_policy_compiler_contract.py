"""``AgentgatewayPolicyCompiler`` against the ``PolicyCompiler`` contract."""

import pytest

from governor_core.ports.policy_compiler import PolicyCompiler
from governor_gateway_agentgateway import AgentgatewayPolicyCompiler
from governor_testkit.contracts.policy_compiler import PolicyCompilerContract


class TestAgentgatewayPolicyCompiler(PolicyCompilerContract):
    @pytest.fixture
    def compiler(self) -> PolicyCompiler:
        return AgentgatewayPolicyCompiler()
