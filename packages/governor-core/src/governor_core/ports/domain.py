"""The ``DomainPack`` port: everything domain-specific (architecture 7.8).

0.4 defined the lifecycle, the goals' tool lists, the engine policy and the
phase gates. 1.3 added the prompts, the tool catalog its targets serve and the
progress signal. Context providers and the outcome builder are parts of the
engine policy (``on_phase_start`` and ``finalize``). Later phases add the
memory policy, the output guard and the rest, so this protocol is **not**
frozen yet.

``phase_gates`` returns new gate instances on every call: domain gates may
keep state across one visit (a scorecard, a baseline shape), so a worker calls
it once per visit and never shares the gates between visits.
"""

from __future__ import annotations

import copy

from collections.abc import Iterable, Mapping
from typing import Protocol, runtime_checkable

from governor_core.engine_policy import EnginePolicy, NullEnginePolicy
from governor_core.fail_mode import FailMode
from governor_core.hooks import PhaseGate
from governor_core.lifecycle.loader import GoalToolLists
from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.policy.catalog import ToolCatalog
from governor_core.progress import ProgressSignal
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
        """New instances of the domain's gates for one visit; they run after the core's generic gates."""
        ...

    def prompt(self, phase: str, goal: str | None = None) -> str:
        """The phase's prompt text for the run's goal (the lifecycle names the default)."""
        ...

    def tool_catalog(self) -> ToolCatalog:
        """Every tool the domain's targets serve, with ``engine_only`` marked."""
        ...

    def progress_signal(self) -> ProgressSignal | None:
        """The domain's fitness measure, or ``None`` if it has none."""
        ...


class StubDomainPack:
    """A domain pack assembled from given parts. ``phase_gates`` returns copies of the given gates."""

    def __init__(
        self,
        schema: LifecycleSchema,
        *,
        policy: EnginePolicy | None = None,
        gates: Iterable[PhaseGate] = (),
        goal_tools: GoalToolLists | None = None,
        prompts: Mapping[str, str] | None = None,
        catalog: ToolCatalog | None = None,
        progress: ProgressSignal | None = None,
    ) -> None:
        self._schema = schema
        self._policy = policy or NullEnginePolicy()
        self._gates = tuple(gates)
        self._goal_tools = goal_tools or {}
        self._prompts = dict(prompts or {})
        self._catalog = catalog or ToolCatalog(tools=())
        self._progress = progress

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
        return tuple(copy.deepcopy(gate) for gate in self._gates)

    def prompt(self, phase: str, goal: str | None = None) -> str:
        """The text given for the phase, else the lifecycle's prompt reference itself."""
        return self._prompts.get(phase, self._schema.get_phase(phase).prompt)

    def tool_catalog(self) -> ToolCatalog:
        return self._catalog

    def progress_signal(self) -> ProgressSignal | None:
        return self._progress


DOMAIN_PORT = Port[DomainPack](name="domain", fail_mode=FailMode.CLOSED)
