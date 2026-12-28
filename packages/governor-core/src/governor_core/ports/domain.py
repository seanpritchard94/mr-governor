"""The ``DomainPack`` port: everything domain-specific (architecture 7.8).

0.4 defined the lifecycle, the goals' tool lists, the engine policy and the
phase gates. 1.4 adds :meth:`DomainPack.engine_profile`: the tool servers the
engine launches, the tool catalog, the checkpoint target and restore skip
list, the prompts and the progress signal. 4.2 adds
:meth:`DomainPack.memory_policy`. Later phases add the rest (output guard and
the like), so this protocol is **not** frozen yet.

5.3 adds :meth:`DomainPack.questions`: the domain's own decision-model
questions, as a catalog named ``<domain>.<question>``
(``governor_core.questions``). A caller merges it with the core's catalog.

6.5 adds :meth:`DomainPack.output_guard`: which of a run's final outputs the
engine screens at G6 (``governor_core.output_guard``).

``phase_gates`` returns new gate instances on every call: domain gates may
keep state across one visit (a scorecard, a baseline shape), so a worker calls
it once per visit and never shares the gates between visits.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from governor_core.engine.profile import EngineProfile
from governor_core.engine_policy import EnginePolicy, NullEnginePolicy
from governor_core.fail_mode import FailMode
from governor_core.hooks import PhaseGate
from governor_core.lifecycle.loader import GoalToolLists
from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.memory_policy import MemoryPolicy, NullMemoryPolicy
from governor_core.output_guard import OutputGuard
from governor_core.policy.catalog import ToolCatalog
from governor_core.questions import QuestionCatalog
from governor_core.registry import Port
from governor_core.telemetry import NoOutcomeTelemetry, OutcomeTelemetry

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

    def engine_profile(self) -> EngineProfile:
        """What the engine launches, checkpoints and prompts with (plan 1.4)."""
        ...

    def outcome_telemetry(self) -> OutcomeTelemetry:
        """The run-span attributes mapped from the domain's outcome (plan 1.6)."""
        ...

    def memory_policy(self) -> MemoryPolicy:
        """What the domain remembers across runs and how it reads it back (plan 4.2)."""

    def questions(self) -> QuestionCatalog:
        """The domain's decision-model questions, each named ``<domain>.<question>`` (plan 5.3)."""
        ...

    def output_guard(self) -> OutputGuard:
        """Which of a run's final outputs the engine screens at G6 (plan 6.5)."""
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
        profile: EngineProfile | None = None,
        telemetry: OutcomeTelemetry | None = None,
        memory: MemoryPolicy | None = None,
        questions: QuestionCatalog | None = None,
        output_guard: OutputGuard | None = None,
    ) -> None:
        self._schema = schema
        self._policy = policy or NullEnginePolicy()
        self._gates = tuple(gates)
        self._goal_tools = goal_tools or {}
        self._profile = profile or EngineProfile(tool_catalog=ToolCatalog(tools=()))
        self._telemetry = telemetry or NoOutcomeTelemetry()
        self._memory = memory or NullMemoryPolicy()
        self._questions = questions or QuestionCatalog()
        self._output_guard = output_guard or OutputGuard()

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

    def engine_profile(self) -> EngineProfile:
        return self._profile

    def outcome_telemetry(self) -> OutcomeTelemetry:
        return self._telemetry

    def memory_policy(self) -> MemoryPolicy:
        return self._memory

    def questions(self) -> QuestionCatalog:
        return self._questions

    def output_guard(self) -> OutputGuard:
        return self._output_guard


DOMAIN_PORT = Port[DomainPack](name="domain", fail_mode=FailMode.CLOSED)
