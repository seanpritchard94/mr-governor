"""The ``DomainPack`` contract: its parts fit together and resolve against its tool catalog.

The ``domain_pack`` fixture is the pack; ``tool_catalog`` the catalog its
targets serve (by default the pack's own ``tool_catalog()``; a pack whose
servers publish a manifest overrides it with that); ``control_plane`` the
core's control-plane tools its engine role must hold.
"""

from __future__ import annotations

import pytest

from governor_core.engine_policy import EnginePolicy
from governor_core.hooks import PhaseGate
from governor_core.lifecycle import EngineGrants, resolve_lifecycle
from governor_core.policy.catalog import ToolCatalog
from governor_core.policy.names import QualifiedTool
from governor_core.ports.domain import DomainPack
from governor_core.progress import ProgressSignal

__all__ = ["DomainPackContract"]


class DomainPackContract:
    @pytest.fixture
    def domain_pack(self) -> DomainPack:
        raise NotImplementedError("override domain_pack")

    @pytest.fixture
    def tool_catalog(self, domain_pack: DomainPack) -> ToolCatalog:
        return domain_pack.tool_catalog()

    @pytest.fixture
    def control_plane(self) -> frozenset[QualifiedTool]:
        return frozenset()

    def test_satisfies_the_protocol(self, domain_pack: DomainPack) -> None:
        assert isinstance(domain_pack, DomainPack)

    def test_name_matches_the_lifecycle(self, domain_pack: DomainPack) -> None:
        assert domain_pack.name == domain_pack.lifecycle().domain

    def test_the_lifecycle_resolves_against_the_catalog(
        self,
        domain_pack: DomainPack,
        tool_catalog: ToolCatalog,
        control_plane: frozenset[QualifiedTool],
    ) -> None:
        schema = domain_pack.lifecycle()
        policy = domain_pack.engine_policy()
        resolved = resolve_lifecycle(
            schema,
            catalog=tool_catalog,
            goal_tools=domain_pack.goal_tool_lists(schema),
            engine=EngineGrants(control_plane=control_plane, declared=policy.declared_tools),
        )
        goals: list[str | None] = [*sorted(resolved.goals)] or [None]
        for goal in goals:
            for role in resolved.phase_roles(goal).values():
                assert role in resolved.policy.roles

    def test_parts_satisfy_their_protocols(self, domain_pack: DomainPack) -> None:
        assert isinstance(domain_pack.engine_policy(), EnginePolicy)
        gates = domain_pack.phase_gates()
        assert all(isinstance(gate, PhaseGate) for gate in gates)
        names = [gate.name for gate in gates]
        assert len(names) == len(set(names)), "gate names must be unique"

    def test_every_phase_has_a_prompt_for_every_goal(self, domain_pack: DomainPack) -> None:
        schema = domain_pack.lifecycle()
        goals: list[str | None] = [None, *sorted(domain_pack.goal_tool_lists(schema))]
        for phase in schema.phases:
            for goal in goals:
                assert domain_pack.prompt(phase.id, goal).strip(), (phase.id, goal)

    def test_gates_are_new_for_each_visit(self, domain_pack: DomainPack) -> None:
        first, second = domain_pack.phase_gates(), domain_pack.phase_gates()
        assert [g.name for g in first] == [g.name for g in second]
        assert not any(a is b for a, b in zip(first, second, strict=True)), (
            "phase_gates() must build new gates for each visit"
        )

    def test_progress_signal_satisfies_its_protocol(self, domain_pack: DomainPack) -> None:
        signal = domain_pack.progress_signal()
        assert signal is None or isinstance(signal, ProgressSignal)
        if signal is not None:
            assert signal.measure(()) is None, "a visit with no tool results has no score"
