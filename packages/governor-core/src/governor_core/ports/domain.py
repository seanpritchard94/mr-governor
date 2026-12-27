"""The ``DomainPack`` port: everything domain-specific (architecture 7.8).

Only the parts 0.4 defines are here: the lifecycle, the goals' tool lists,
the engine policy and the phase gates. Phase 1 adds the MCP targets, prompts,
context providers, progress signal, memory policy, output guard and outcome
builder, so this protocol is **not** frozen yet.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from governor_core.engine_policy import EnginePolicy, NullEnginePolicy
from governor_core.fail_mode import FailMode
from governor_core.hooks import PhaseGate
from governor_core.lifecycle.loader import GoalToolLists
from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.registry import Port

__all__ = ["DOMAIN_PORT", "DomainPack", "StubDomainPack"]


@runtime_checkable
class DomainPack(Protocol):
    @property
    def name(self) -> str:
        """Matches the lifecycle's ``domain``."""
        ...

    def lifecycle(self) -> LifecycleSchema:
        """The domain's lifecycle, before goal expansion."""
        ...

    def goal_tool_lists(self, schema: LifecycleSchema) -> GoalToolLists:
        """Its goals' tool lists, read from ``schema.domain_config`` with the domain's model."""
        ...

    def engine_policy(self) -> EnginePolicy: ...

    def phase_gates(self) -> tuple[PhaseGate, ...]:
        """The domain's gates, which run after the core's generic gates."""
        ...


class StubDomainPack:
    """A domain pack assembled from given parts."""

    def __init__(
        self,
        schema: LifecycleSchema,
        *,
        policy: EnginePolicy | None = None,
        gates: Iterable[PhaseGate] = (),
        goal_tools: GoalToolLists | None = None,
    ) -> None:
        self._schema = schema
        self._policy = policy or NullEnginePolicy()
        self._gates = tuple(gates)
        self._goal_tools = goal_tools or {}

    @property
    def name(self) -> str:
        return self._schema.domain

    def lifecycle(self) -> LifecycleSchema:
        return self._schema

    def goal_tool_lists(self, schema: LifecycleSchema) -> GoalToolLists:
        return self._goal_tools

    def engine_policy(self) -> EnginePolicy:
        return self._policy

    def phase_gates(self) -> tuple[PhaseGate, ...]:
        return self._gates


DOMAIN_PORT = Port[DomainPack](name="domain", fail_mode=FailMode.CLOSED)
