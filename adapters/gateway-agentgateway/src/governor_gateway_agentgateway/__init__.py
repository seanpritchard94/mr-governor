"""mr-governor's agentgateway adapter: the policy compiler and the gateway's wire knowledge (plan 2.2)."""

from importlib.metadata import version

from governor_gateway_agentgateway.compiler import (
    POLICIES_FILE,
    AgentgatewayPolicyCompiler,
    PolicyCompileError,
)
from governor_gateway_agentgateway.denials import AGENTGATEWAY_DENIALS

__version__ = version("governor-gateway-agentgateway")

__all__ = [
    "AGENTGATEWAY_DENIALS",
    "POLICIES_FILE",
    "AgentgatewayPolicyCompiler",
    "PolicyCompileError",
    "__version__",
]
