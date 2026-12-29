"""The ``PolicyCompiler`` contract: pure, deterministic, and sensitive to the policy."""

from __future__ import annotations

import pytest

from governor_core.lifecycle.schema import Budgets
from governor_core.policy.model import PolicyModel, Role, RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.ports.policy_compiler import CompiledPolicy, PolicyCompiler

__all__ = ["PolicyCompilerContract", "contract_policy"]


def contract_policy(*extra_tools: str, risky: tuple[str, ...] = ()) -> PolicyModel:
    tools = {"contract/echo", "contract/fail", *extra_tools}
    agent = Role(
        name="contract.agent",
        kind=RoleKind.AGENT,
        tools=frozenset(QualifiedTool.parse(t) for t in tools),
    )
    engine = Role(
        name="contract.engine",
        kind=RoleKind.ENGINE,
        tools=frozenset({QualifiedTool.parse("contract/seed_config")}),
    )
    catalog = agent.tools | engine.tools | {QualifiedTool.parse("contract/secret")}
    return PolicyModel(
        roles={r.name: r for r in (agent, engine)},
        catalog=frozenset(catalog),
        risky=frozenset(QualifiedTool.parse(t) for t in risky),
    )


BUDGETS = {"contract.agent": Budgets(tool_calls=10, turns=20)}


class PolicyCompilerContract:
    @pytest.fixture
    def compiler(self) -> PolicyCompiler:
        raise NotImplementedError("override compiler")

    def test_satisfies_the_protocol(self, compiler: PolicyCompiler) -> None:
        assert isinstance(compiler, PolicyCompiler)

    def test_compiles_to_named_text_files(self, compiler: PolicyCompiler) -> None:
        compiled = compiler.compile(contract_policy(), BUDGETS)
        assert isinstance(compiled, CompiledPolicy)
        assert compiled.files
        assert all(compiled.files.keys()), "every file has a name"
        assert all(compiled.files.values()), "no file is empty"

    def test_is_deterministic(self, compiler: PolicyCompiler) -> None:
        assert compiler.compile(contract_policy(), BUDGETS) == compiler.compile(
            contract_policy(), BUDGETS
        )

    def test_a_changed_role_changes_the_output(self, compiler: PolicyCompiler) -> None:
        before = compiler.compile(contract_policy(), BUDGETS)
        after = compiler.compile(contract_policy("contract/slow"), BUDGETS)
        assert before != after

    def test_a_changed_risky_mark_changes_the_output(self, compiler: PolicyCompiler) -> None:
        """A domain's risky marks (plan 6.7) reach the compiled policy."""
        before = compiler.compile(contract_policy(), BUDGETS)
        after = compiler.compile(contract_policy(risky=("contract/echo",)), BUDGETS)
        assert before != after
