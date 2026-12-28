"""The ``governor.policy_compiler`` entry point: ``agentgateway = "governor_gateway_agentgateway.loader:load"``."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from governor_core.ports.policy_compiler import PolicyCompiler
from governor_core.registry import AdapterOptions, parse_options
from governor_gateway_agentgateway.compiler import AgentgatewayPolicyCompiler

__all__ = ["AgentgatewayCompilerOptions", "load"]


class AgentgatewayCompilerOptions(BaseModel):
    """No options yet: the gateway version is pinned (decision record 0001)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def load(options: AdapterOptions) -> PolicyCompiler:
    parse_options(AgentgatewayCompilerOptions, options)
    return AgentgatewayPolicyCompiler()
