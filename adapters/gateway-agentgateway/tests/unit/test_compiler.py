"""The compiled policy's shape. Whether the gateway enforces it is the policy suite's job
(``apps/mrg-cli/tests/policy``), which runs this output in a real agentgateway."""

from typing import Any

import pytest
import yaml

from governor_core.lifecycle.schema import Budgets
from governor_core.policy.model import PolicyModel, Role, RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.ports.policy_compiler import POLICY_COMPILER_PORT
from governor_core.registry import Registry
from governor_gateway_agentgateway import (
    LLM_POLICIES_FILE,
    POLICIES_FILE,
    AgentgatewayPolicyCompiler,
    PolicyCompileError,
)
from governor_gateway_agentgateway.cel import list_of, string
from governor_gateway_agentgateway.compiler import (
    MAX_BUDGET_ENTRIES,
    MODELS_CLAIM_RULE,
    PHASE_VISIT_KEY,
    run_binding,
)


def _role(name: str, *tools: str, kind: RoleKind = RoleKind.AGENT) -> Role:
    return Role(name=name, kind=kind, tools=frozenset(QualifiedTool.parse(t) for t in tools))


POLICY = PolicyModel(
    roles={
        "x.read": _role("x.read", "notes/read", "notes/get_job_status"),
        "x.engine": _role("x.engine", "notes/seed", kind=RoleKind.ENGINE),
    },
    catalog=frozenset(
        QualifiedTool.parse(t) for t in ("notes/read", "notes/get_job_status", "notes/seed")
    ),
)


def _compiled(budgets: dict[str, Budgets] | None = None) -> dict[str, Any]:
    compiled = AgentgatewayPolicyCompiler().compile(POLICY, budgets or {})
    assert set(compiled.files) == {POLICIES_FILE, LLM_POLICIES_FILE}
    text = compiled.files[POLICIES_FILE]
    assert text.startswith("# yaml-language-server"), "the header says it is generated"
    data: dict[str, Any] = yaml.safe_load(text)
    return data


def test_every_role_gets_one_allow_rule_with_its_sorted_tools() -> None:
    rules = _compiled()["mcpAuthorization"]["rules"]
    assert rules[0] == {
        "allow": 'jwt.role == "x.engine" && (mcp.tool.target + "/" + mcp.tool.name) in ["notes/seed"]'
    }
    assert rules[1] == {
        "allow": 'jwt.role == "x.read" && (mcp.tool.target + "/" + mcp.tool.name) in '
        '["notes/get_job_status", "notes/read"]'
    }


def test_the_catalog_role_lists_and_the_overlay_requires() -> None:
    rules = _compiled()["mcpAuthorization"]["rules"]
    assert rules[-2] == {"allow": 'jwt.role == "catalog" && mcp.methodName == "tools/list"'}
    assert rules[-1] == {
        "require": '!has(jwt.deny) || !((mcp.tool.target + "/" + mcp.tool.name) in jwt.deny)'
    }


def test_the_run_binding_is_a_static_path_rule() -> None:
    """The shared endpoint admits the catalog role and the engine roles (plan 4.3)."""
    assert _compiled()["authorization"] == {"rules": [{"require": run_binding(["x.engine"])}]}
    assert run_binding(["x.engine"]) == (
        'request.path == "/runs/" + jwt.run_id + "/mcp" '
        '|| (jwt.role in ["catalog", "x.engine"] && request.path == "/mcp")'
    )
    assert run_binding() == (
        'request.path == "/runs/" + jwt.run_id + "/mcp" '
        '|| (jwt.role in ["catalog"] && request.path == "/mcp")'
    )


def test_budgets_become_never_refilling_limits_per_sub_without_job_status() -> None:
    data = _compiled({"x.read": Budgets(tool_calls=3, turns=9), "x.engine": Budgets(turns=2)})
    (entry,) = data["localRateLimit"]["conditional"]
    assert entry == {
        "condition": 'mcp.methodName == "tools/call" && jwt.role == "x.read" '
        '&& !(mcp.tool.name in ["get_job_status"])',
        "type": "requests",
        "maxTokens": 3,
        "tokensPerFill": 3,
        "fillInterval": "8760h",
        "key": "jwt.sub",
    }


def test_no_tool_call_budget_no_rate_limit() -> None:
    assert "localRateLimit" not in _compiled({"x.read": Budgets(turns=4)})


def test_budgets_for_an_unknown_role_are_refused() -> None:
    with pytest.raises(PolicyCompileError, match="x.ghost"):
        AgentgatewayPolicyCompiler().compile(POLICY, {"x.ghost": Budgets(tool_calls=1)})


def test_more_budgeted_roles_than_the_gateway_accepts_are_refused() -> None:
    roles = {f"r.{i}": _role(f"r.{i}", "notes/read") for i in range(MAX_BUDGET_ENTRIES + 1)}
    policy = PolicyModel(roles=roles, catalog=frozenset({QualifiedTool.parse("notes/read")}))
    budgets = {name: Budgets(tool_calls=1) for name in roles}
    with pytest.raises(PolicyCompileError, match="at most 64"):
        AgentgatewayPolicyCompiler().compile(policy, budgets)


def test_the_output_does_not_depend_on_declaration_order() -> None:
    reordered = PolicyModel(
        roles=dict(reversed(list(POLICY.roles.items()))), catalog=POLICY.catalog
    )
    compiler = AgentgatewayPolicyCompiler()
    assert compiler.compile(reordered, {}) == compiler.compile(POLICY, {})


@pytest.mark.parametrize("value", ['a"b', "a\\b", "a b", ""])
def test_cel_strings_refuse_anything_outside_the_name_patterns(value: str) -> None:
    with pytest.raises(ValueError, match="CEL"):
        string(value)


def test_cel_lists_are_sorted_and_distinct() -> None:
    assert list_of(["b", "a", "b"]) == '["a", "b"]'


def test_the_registry_finds_the_adapter() -> None:
    compiler = Registry(POLICY_COMPILER_PORT).create("agentgateway")
    assert isinstance(compiler, AgentgatewayPolicyCompiler)


def _llm(budgets: dict[str, Budgets] | None = None, policy: PolicyModel = POLICY) -> dict[str, Any]:
    text = AgentgatewayPolicyCompiler().compile(policy, budgets or {}).files[LLM_POLICIES_FILE]
    assert text.startswith("# yaml-language-server"), "the header says it is generated"
    data: dict[str, Any] = yaml.safe_load(text)
    return data


def test_a_model_call_needs_a_token_naming_its_model() -> None:
    """Plan 3.3: the engine names the run's bound model in the token's models claim."""
    assert _llm()["authorization"] == {"rules": [{"require": MODELS_CLAIM_RULE}]}
    assert MODELS_CLAIM_RULE == "has(jwt.models) && llm.requestModel in jwt.models"


def test_turn_budgets_become_one_per_visit_model_call_limit_at_the_loosest() -> None:
    policy = PolicyModel(
        roles={
            "x.read": _role("x.read", "notes/read"),
            "x.write": _role("x.write", "notes/seed"),
        },
        catalog=frozenset(QualifiedTool.parse(t) for t in ("notes/read", "notes/seed")),
    )
    limits = _llm({"x.read": Budgets(turns=10), "x.write": Budgets(turns=30)}, policy)
    assert limits["localRateLimit"] == [
        {
            "type": "requests",
            "maxTokens": 30,
            "tokensPerFill": 30,
            "fillInterval": "8760h",
            "key": PHASE_VISIT_KEY,
        }
    ]


def test_a_role_with_no_turn_budget_leaves_model_calls_unlimited_at_the_gateway() -> None:
    policy = PolicyModel(
        roles={
            "x.read": _role("x.read", "notes/read"),
            "x.write": _role("x.write", "notes/seed"),
        },
        catalog=frozenset(QualifiedTool.parse(t) for t in ("notes/read", "notes/seed")),
    )
    assert "localRateLimit" not in _llm({"x.read": Budgets(turns=10)}, policy)
    assert "localRateLimit" not in _llm(
        {"x.read": Budgets(turns=10), "x.write": Budgets(tool_calls=5)}, policy
    )
