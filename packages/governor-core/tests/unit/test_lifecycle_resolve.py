"""Goal expansion, engine roles and validation against the tool catalog.

These go through the real path: `load_lifecycle`, then the domain's own
`domain_config` model, then `resolve_lifecycle`, then the policy model.
"""

from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from governor_core.engine import EngineProfile, shared_targets
from governor_core.lifecycle import (
    Budgets,
    EngineGrants,
    LifecycleError,
    LifecycleSchema,
    ResolvedLifecycle,
    UnknownGoalError,
    load_lifecycle,
    parse_lifecycle,
    resolve_lifecycle,
)
from governor_core.policy import CATALOG_ROLE, Action, QualifiedTool, RoleKind, ToolCatalog


class ExampleConfig(BaseModel):
    """What a domain pack's `domain_config` model would look like."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    goals: dict[str, dict[str, list[str]]]


def q(text: str) -> QualifiedTool:
    return QualifiedTool.parse(text)


def qs(*texts: str) -> frozenset[QualifiedTool]:
    return frozenset(q(t) for t in texts)


def _resolve(
    schema: LifecycleSchema, catalog: ToolCatalog, grants: EngineGrants | None = None
) -> ResolvedLifecycle:
    config = schema.domain_config_as(ExampleConfig)
    return resolve_lifecycle(schema, catalog=catalog, goal_tools=config.goals, engine=grants)


@pytest.fixture
def resolved(
    example_path: Path, example_catalog: ToolCatalog, example_grants: EngineGrants
) -> ResolvedLifecycle:
    return _resolve(load_lifecycle(example_path), example_catalog, example_grants)


# ----- goal expansion -----------------------------------------------------------------


def test_a_goal_role_expands_into_one_plain_role_per_goal(resolved: ResolvedLifecycle) -> None:
    names = resolved.policy.role_names()
    assert "example.draft" not in names
    assert {"example.draft.summary", "example.draft.report"} <= names
    assert resolved.role("example.draft.summary").tools == qs(
        "notes/summarize", "memory/recall_memory"
    )
    assert resolved.role("example.draft.report").tools == qs(
        "notes/summarize", "notes/outline", "memory/recall_memory"
    )


def test_each_phase_gets_the_role_for_the_runs_goal(resolved: ResolvedLifecycle) -> None:
    assert resolved.phase_roles("report") == {
        "Gather": "example.gather",
        "Draft": "example.draft.report",
        "Review": "example.review",
    }
    assert resolved.phase_role("Draft", "summary") == "example.draft.summary"


def test_the_runs_role_decides_its_tools_end_to_end(resolved: ResolvedLifecycle) -> None:
    role = resolved.phase_role("Draft", "summary")
    assert resolved.policy.allows(role, q("notes/summarize"))
    assert not resolved.policy.allows(role, q("notes/outline"))
    assert not resolved.policy.allows(role, q("notes/search"))


def test_a_goal_dependent_phase_needs_a_known_goal(resolved: ResolvedLifecycle) -> None:
    with pytest.raises(UnknownGoalError, match="none was given"):
        resolved.phase_role("Draft")
    with pytest.raises(UnknownGoalError, match="unknown goal 'poem'"):
        resolved.phase_role("Draft", "poem")
    # A plain role does not depend on the goal.
    assert resolved.phase_role("Gather") == "example.gather"


def test_every_resolved_role_is_plain(resolved: ResolvedLifecycle) -> None:
    for role in resolved.policy.roles.values():
        assert all(not str(t).startswith("$") for t in role.tools)


def test_a_goal_list_a_goal_lacks(
    example_schema: LifecycleSchema, example_catalog: ToolCatalog
) -> None:
    goals: dict[str, dict[str, list[str]]] = {
        "summary": {"draft_tools": ["notes/summarize"]},
        "report": {"other": []},
    }
    with pytest.raises(LifecycleError, match="goal 'report' has no tool list 'draft_tools'"):
        resolve_lifecycle(example_schema, catalog=example_catalog, goal_tools=goals)


def test_goal_roles_with_no_goals(
    example_schema: LifecycleSchema, example_catalog: ToolCatalog
) -> None:
    with pytest.raises(LifecycleError, match="declares no goals"):
        resolve_lifecycle(example_schema, catalog=example_catalog)


def test_goal_lists_must_hold_qualified_names(
    example_schema: LifecycleSchema, example_catalog: ToolCatalog
) -> None:
    goals = {"summary": {"draft_tools": ["summarize"]}}
    with pytest.raises(LifecycleError, match="goal 'summary' list 'draft_tools'.*not qualified"):
        resolve_lifecycle(example_schema, catalog=example_catalog, goal_tools=goals)


@pytest.mark.parametrize("goal", ["a.b", "Upper", ""])
def test_goal_names_must_fit_in_a_role_name(
    example_schema: LifecycleSchema, example_catalog: ToolCatalog, goal: str
) -> None:
    goals = {goal: {"draft_tools": ["notes/summarize"]}}
    with pytest.raises(LifecycleError, match="goal"):
        resolve_lifecycle(example_schema, catalog=example_catalog, goal_tools=goals)


def test_an_expanded_name_may_not_collide_with_a_declared_role() -> None:
    schema = parse_lifecycle(
        """
domain: d
initial_phase: A
model_tiers: [standard]
default_model_tier: standard
roles:
  r.x: { tools: ["$goal.tools"] }
  r.x.g: { tools: [t/a] }
phases:
  - { id: A, role: r.x, prompt: p, transitions: [{ "on": success, target: B }] }
  - { id: B, role: r.x.g, prompt: p, transitions: [{ "on": success }] }
"""
    )
    with pytest.raises(LifecycleError, match="'r.x.g' is declared and also produced"):
        resolve_lifecycle(
            schema, catalog=ToolCatalog.of(["t/a"]), goal_tools={"g": {"tools": ["t/a"]}}
        )


# ----- engine roles ----------------------------------------------------------------------


def test_the_engine_role_holds_listed_control_plane_and_declared_tools(
    resolved: ResolvedLifecycle,
) -> None:
    engine = resolved.role("example.engine")
    assert engine.kind is RoleKind.ENGINE
    assert engine.tools == qs(
        "memory/recall_memory", "memory/remember", "notes/cancel_jobs", "notes/seed_config"
    )


def test_engine_grants_need_an_engine_role(
    example_catalog: ToolCatalog, example_grants: EngineGrants
) -> None:
    schema = parse_lifecycle(
        """
domain: d
initial_phase: A
model_tiers: [standard]
default_model_tier: standard
roles: { r.a: { tools: [notes/read] } }
phases: [{ id: A, role: r.a, prompt: p, transitions: [{ "on": success }] }]
"""
    )
    with pytest.raises(LifecycleError, match="declares no engine role"):
        resolve_lifecycle(schema, catalog=example_catalog, engine=example_grants)


# ----- validation against the catalog -------------------------------------------------------


def test_rejects_unknown_tools(example_schema: LifecycleSchema) -> None:
    catalog = ToolCatalog.of(
        ["notes/search", "notes/read", "notes/summarize", "notes/outline", "memory/recall_memory"],
        engine_only=["memory/remember"],
    )
    with pytest.raises(LifecycleError) as caught:
        _resolve(example_schema, catalog)
    assert caught.value.problems == ("role 'example.review': unknown tool notes/score",)


def test_rejects_unknown_declared_engine_tools(
    example_schema: LifecycleSchema, example_catalog: ToolCatalog
) -> None:
    grants = EngineGrants(declared=qs("notes/not_served"))
    with pytest.raises(LifecycleError, match="'example.engine': unknown tool notes/not_served"):
        _resolve(example_schema, example_catalog, grants)


def test_rejects_an_agent_role_holding_an_engine_only_tool(example_catalog: ToolCatalog) -> None:
    text = (Path(__file__).parent / "fixtures" / "example_lifecycle.yaml").read_text(
        encoding="utf-8"
    )
    schema = parse_lifecycle(
        text.replace("tools: [notes/read, notes/score]", "tools: [notes/read, memory/remember]")
    )
    with pytest.raises(
        LifecycleError, match="agent role 'example.review' holds engine-only tool memory/remember"
    ):
        _resolve(schema, example_catalog)


def test_rejects_an_agent_role_holding_a_control_plane_tool() -> None:
    schema = parse_lifecycle(
        """
domain: d
initial_phase: A
model_tiers: [standard]
default_model_tier: standard
roles: { r.a: { tools: [t/cancel_jobs] } }
phases: [{ id: A, role: r.a, prompt: p, transitions: [{ "on": success }] }]
"""
    )
    # The catalog forgot to mark it engine_only; the core's control-plane list still catches it.
    grants = EngineGrants(control_plane=qs("t/cancel_jobs"))
    with pytest.raises(LifecycleError, match="holds engine-only tool t/cancel_jobs"):
        resolve_lifecycle(schema, catalog=ToolCatalog.of(["t/cancel_jobs"]), engine=grants)


def test_reports_every_problem_at_once(example_schema: LifecycleSchema) -> None:
    with pytest.raises(LifecycleError) as caught:
        _resolve(example_schema, ToolCatalog.of([]))
    assert len(caught.value.problems) > 5


# ----- the catalog role and deny overlay on the resolved policy --------------------------------


def test_the_catalog_role_lists_engine_only_tools_too(resolved: ResolvedLifecycle) -> None:
    assert q("notes/seed_config") in resolved.policy.visible_tools(CATALOG_ROLE)
    assert not resolved.policy.allows(CATALOG_ROLE, q("notes/read"), Action.CALL)


def test_a_backtrack_deny_overlay_narrows_the_phase_role(resolved: ResolvedLifecycle) -> None:
    role = resolved.phase_role("Gather", "report")
    deny = qs("notes/search")
    assert resolved.policy.callable_tools(role, deny) == qs("notes/read", "memory/recall_memory")


# ----- role budgets (for the policy compiler) -------------------------------------------


def test_each_agent_role_gets_its_phase_budgets(resolved: ResolvedLifecycle) -> None:
    budgets = resolved.role_budgets()
    assert set(budgets) == {
        "example.gather",
        "example.draft.summary",
        "example.draft.report",
        "example.review",
    }, "engine roles hold no phase budgets"
    assert budgets["example.gather"] == Budgets(tool_calls=20, turns=40, deadline_seconds=600)
    assert budgets["example.draft.report"].tool_calls == 40
    assert budgets["example.draft.summary"].tool_calls == 40


def test_a_shared_role_gets_the_loosest_limits(example_catalog: ToolCatalog) -> None:
    schema = parse_lifecycle(
        """
domain: shared
initial_phase: A
model_tiers: [standard]
default_model_tier: standard
roles:
  r.shared: { tools: [notes/read] }
phases:
  - { id: A, role: r.shared, prompt: a, budgets: { tool_calls: 5, turns: 9 },
      transitions: [{ "on": success, target: B }] }
  - { id: B, role: r.shared, prompt: b, budgets: { tool_calls: 8 },
      transitions: [{ "on": success, target: null }] }
"""
    )
    budgets = resolve_lifecycle(schema, catalog=example_catalog).role_budgets()
    assert budgets == {"r.shared": Budgets(tool_calls=8)}, "B sets no turn limit, so none binds"


# ----- shared targets (decision record 0026, leak 2) ---------------------------------


def test_shared_targets_are_the_named_targets_no_launch_starts(
    resolved: ResolvedLifecycle, example_catalog: ToolCatalog
) -> None:
    # The roles name notes (launched) and memory (run by the deployment), so
    # each launch asks the launcher to join memory, and only memory.
    profile = EngineProfile(tool_catalog=example_catalog, tool_servers=("notes",))
    assert shared_targets(resolved, profile) == {"memory"}
    both = EngineProfile(tool_catalog=example_catalog, tool_servers=("notes", "memory"))
    assert shared_targets(resolved, both) == frozenset()
