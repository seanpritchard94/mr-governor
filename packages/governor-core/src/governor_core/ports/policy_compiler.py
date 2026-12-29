"""The ``PolicyCompiler`` port: lifecycle roles and budgets to gateway configuration.

Compilation is offline and pure: the input is the resolved policy model and
each role's budgets, and the output is a set of named configuration files.
The policy model's ``risky`` tools (plan 6.7) must reach the output too, so
the gateway can send their calls to G4.
The policy suite (plan 2.2) runs the output in a real gateway.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from governor_core.fail_mode import FailMode
from governor_core.lifecycle.schema import Budgets
from governor_core.policy.model import PolicyModel
from governor_core.registry import Port

__all__ = ["POLICY_COMPILER_PORT", "CompiledPolicy", "PolicyCompiler", "StubPolicyCompiler"]


class CompiledPolicy(BaseModel):
    """Configuration files by name, ready to write next to the gateway."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    files: Mapping[str, str]


@runtime_checkable
class PolicyCompiler(Protocol):
    def compile(self, policy: PolicyModel, budgets: Mapping[str, Budgets]) -> CompiledPolicy:
        """Compile ``policy``. ``budgets`` maps role names to their per-token limits."""
        ...


class StubPolicyCompiler:
    """Writes the policy model as JSON. Useful only to exercise the port."""

    def compile(self, policy: PolicyModel, budgets: Mapping[str, Budgets]) -> CompiledPolicy:
        roles = {
            name: sorted(str(tool) for tool in role.tools)
            for name, role in sorted(policy.roles.items())
        }
        limits = {name: budgets[name].model_dump(exclude_none=True) for name in sorted(budgets)}
        risky = sorted(str(tool) for tool in policy.risky)
        body = json.dumps(
            {"roles": roles, "budgets": limits, "risky": risky}, indent=2, sort_keys=True
        )
        return CompiledPolicy(files={"policy.json": body})


POLICY_COMPILER_PORT = Port[PolicyCompiler](name="policy_compiler", fail_mode=FailMode.CLOSED)
"""An authorization port: no "off" mode."""
