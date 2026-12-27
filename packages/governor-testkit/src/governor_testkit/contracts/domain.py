"""The ``DomainPack`` contract: its parts fit together and resolve against its tool catalog.

The ``domain_pack`` fixture is the pack; ``tool_catalog`` the catalog its
targets serve (its manifest, from Phase 1); ``control_plane`` the core's
control-plane tools its engine role must hold.

The ``example`` domain (``domains/example``, plan 1.10) is the reference
pack that passes this suite with every part filled in.
"""

from __future__ import annotations

import pytest

from governor_core.engine.profile import control_plane_tools
from governor_core.engine.workflow import resolve_domain
from governor_core.engine_policy import EnginePolicy
from governor_core.hooks import PhaseGate
from governor_core.lifecycle import EngineGrants, resolve_lifecycle
from governor_core.policy.catalog import ToolCatalog
from governor_core.policy.model import RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.ports.domain import DomainPack

__all__ = ["DomainPackContract"]


class DomainPackContract:
    @pytest.fixture
    def domain_pack(self) -> DomainPack:
        raise NotImplementedError("override domain_pack")

    @pytest.fixture
    def tool_catalog(self) -> ToolCatalog:
        raise NotImplementedError("override tool_catalog")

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

    def test_the_engine_resolves_the_pack(self, domain_pack: DomainPack) -> None:
        """As the engine does, from the profile's catalog and tool servers alone."""
        resolved = resolve_domain(domain_pack)
        profile = domain_pack.engine_profile()
        needed = control_plane_tools(profile) | domain_pack.engine_policy().declared_tools
        engine_roles = [r for r in resolved.policy.roles.values() if r.kind is RoleKind.ENGINE]
        assert engine_roles, "the lifecycle declares no engine role"
        assert all(needed <= role.tools for role in engine_roles)

    def test_phase_gates_are_fresh_on_every_call(self, domain_pack: DomainPack) -> None:
        """The worker asks once per visit, and gates count within a visit (review queue, 1.5)."""
        first, second = domain_pack.phase_gates(), domain_pack.phase_gates()
        assert len(first) == len(second)
        assert all(a is not b for a, b in zip(first, second, strict=True))

    def test_every_phase_prompt_is_in_the_profile(self, domain_pack: DomainPack) -> None:
        profile = domain_pack.engine_profile()
        for phase in domain_pack.lifecycle().phases:
            assert profile.prompt_text(phase.prompt).strip(), f"phase {phase.id!r} has no prompt"

    def test_stagnation_triggers_are_declared(self, domain_pack: DomainPack) -> None:
        signal = domain_pack.engine_profile().progress_signal
        if signal is None:
            return
        declared = {t for phase in domain_pack.lifecycle().phases for t in phase.triggers}
        assert signal.stagnation.triggers <= declared
