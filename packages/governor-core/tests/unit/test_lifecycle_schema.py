"""Lifecycle schema loading and validation.

The first tests are ported from GOVERNOR's `tests/unit/test_lifecycle.py`,
adapted to roles instead of `allowed_tools`. Its two data-science tests (the
Cleaning and FeatureEngineering tool lists) belong to the DS pack (plan 1.3).
"""

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError
from yaml.constructor import ConstructorError

from governor_core.lifecycle import Budgets, LifecycleSchema, load_lifecycle, parse_lifecycle

SAMPLE_YAML = """\
domain: "Test_v1"
initial_phase: "PhaseA"
model_tiers: [standard]
default_model_tier: standard
roles:
  test.a: { tools: [t/tool_a] }
  test.b: { tools: [t/tool_b] }
phases:
  - id: "PhaseA"
    role: test.a
    prompt: "prompts/a.txt"
    transitions:
      - { "on": "success", target: "PhaseB" }
  - id: "PhaseB"
    role: test.b
    prompt: "prompts/b.txt"
    transitions:
      - { "on": "success", target: null }
      - { "on": "failure", target: "PhaseA" }
"""


def _raw(**overrides: Any) -> dict[str, Any]:
    # Any: a raw lifecycle document, as YAML would produce it, before validation.
    raw: dict[str, Any] = {
        "domain": "Bad",
        "initial_phase": "A",
        "model_tiers": ["standard"],
        "default_model_tier": "standard",
        "roles": {"r.a": {"tools": ["t/x"]}},
        "phases": [
            {
                "id": "A",
                "role": "r.a",
                "prompt": "p.txt",
                "transitions": [{"on": "success", "target": None}],
            }
        ],
    }
    raw.update(overrides)
    return raw


def _phase(**overrides: Any) -> dict[str, Any]:
    phase: dict[str, Any] = {
        "id": "A",
        "role": "r.a",
        "prompt": "p.txt",
        "transitions": [{"on": "success", "target": None}],
    }
    phase.update(overrides)
    return phase


# ----- ported from GOVERNOR ------------------------------------------------------


def test_load_valid_schema() -> None:
    schema = parse_lifecycle(SAMPLE_YAML)
    assert schema.domain == "Test_v1"
    assert schema.initial_phase == "PhaseA"
    assert len(schema.phases) == 2


def test_get_phase() -> None:
    phase = parse_lifecycle(SAMPLE_YAML).get_phase("PhaseA")
    assert phase.id == "PhaseA"
    assert phase.role == "test.a"


def test_get_phase_missing() -> None:
    with pytest.raises(KeyError):
        parse_lifecycle(SAMPLE_YAML).get_phase("NoSuchPhase")


def test_invalid_initial_phase() -> None:
    with pytest.raises(ValidationError, match="initial_phase"):
        LifecycleSchema.model_validate(_raw(initial_phase="Missing"))


def test_invalid_transition_target() -> None:
    raw = _raw(phases=[_phase(transitions=[{"on": "go", "target": "NonExistent"}])])
    with pytest.raises(ValidationError, match="unknown target"):
        LifecycleSchema.model_validate(raw)


def test_load_lifecycle_from_file(tmp_path: Path) -> None:
    path = tmp_path / "lifecycle.yaml"
    path.write_text(SAMPLE_YAML, encoding="utf-8")
    assert load_lifecycle(path).domain == "Test_v1"


def test_budgets_default_to_no_limit() -> None:
    # GOVERNOR defaulted max_tool_calls to 20; the core leaves limits to the lifecycle.
    assert parse_lifecycle(SAMPLE_YAML).phase_budgets("PhaseA") == Budgets()


# ----- the example fixture ---------------------------------------------------------


def test_example_loads(example_schema: LifecycleSchema) -> None:
    assert [p.id for p in example_schema.phases] == ["Gather", "Draft", "Review"]
    assert example_schema.max_backtracks == 3


def test_phase_budgets_override_defaults(example_schema: LifecycleSchema) -> None:
    assert example_schema.phase_budgets("Gather") == Budgets(
        tool_calls=20, turns=40, deadline_seconds=600
    )
    assert example_schema.phase_budgets("Draft") == Budgets(
        tool_calls=40, turns=40, deadline_seconds=600
    )
    assert example_schema.budgets.run.cost_usd == 5.0


def test_phase_model_tier_falls_back_to_default(example_schema: LifecycleSchema) -> None:
    assert example_schema.phase_model_tier("Gather") == "fast"
    assert example_schema.phase_model_tier("Draft") == "standard"


class _ExampleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goals: dict[str, dict[str, list[str]]]


def test_domain_config_is_opaque_until_the_domain_validates_it(
    example_schema: LifecycleSchema,
) -> None:
    config = example_schema.domain_config_as(_ExampleConfig)
    assert config.goals["report"]["draft_tools"] == ["notes/summarize", "notes/outline"]


# ----- rejections --------------------------------------------------------------------


def test_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="allowed_tools"):
        LifecycleSchema.model_validate(_raw(phases=[_phase(allowed_tools=["x"])]))


def test_rejects_duplicate_phase_ids() -> None:
    with pytest.raises(ValidationError, match="phase ids repeat"):
        LifecycleSchema.model_validate(_raw(phases=[_phase(), _phase()]))


def test_rejects_a_phase_with_no_transitions() -> None:
    with pytest.raises(ValidationError, match="at least 1"):
        LifecycleSchema.model_validate(_raw(phases=[_phase(transitions=[])]))


def test_rejects_a_repeated_trigger() -> None:
    transitions = [{"on": "success", "target": None}, {"on": "success", "target": "A"}]
    with pytest.raises(ValidationError, match="trigger twice"):
        LifecycleSchema.model_validate(_raw(phases=[_phase(transitions=transitions)]))


def test_rejects_a_phase_naming_an_unknown_role() -> None:
    raw = _raw(phases=[_phase(role="r.missing")], roles={"r.missing2": {"tools": []}})
    with pytest.raises(ValidationError, match="unknown role 'r.missing'"):
        LifecycleSchema.model_validate(raw)


def test_rejects_an_agent_role_no_phase_uses() -> None:
    roles = {"r.a": {"tools": ["t/x"]}, "r.orphan": {"tools": ["t/y"]}}
    with pytest.raises(ValidationError, match=r"no phase uses: \['r.orphan'\]"):
        LifecycleSchema.model_validate(_raw(roles=roles))


def test_an_unused_engine_role_is_fine() -> None:
    roles = {"r.a": {"tools": ["t/x"]}, "r.engine": {"kind": "engine", "tools": ["t/y"]}}
    LifecycleSchema.model_validate(_raw(roles=roles))


def test_rejects_an_engine_role_assigned_to_a_phase() -> None:
    roles = {"r.a": {"kind": "engine", "tools": ["t/x"]}}
    with pytest.raises(ValidationError, match="assigned engine role 'r.a'"):
        LifecycleSchema.model_validate(_raw(roles=roles))


def test_rejects_the_reserved_catalog_role() -> None:
    roles = {"r.a": {"tools": ["t/x"]}, "catalog": {"kind": "engine", "tools": []}}
    with pytest.raises(ValidationError, match="reserved"):
        LifecycleSchema.model_validate(_raw(roles=roles))


@pytest.mark.parametrize("name", ["R.A", "r a", "r/a", '"r"', ".r"])
def test_rejects_role_names_unsafe_for_claims_and_rules(name: str) -> None:
    raw = _raw(roles={name: {"tools": ["t/x"]}}, phases=[_phase(role=name)])
    with pytest.raises(ValidationError, match="role name"):
        LifecycleSchema.model_validate(raw)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("bare_tool", "not qualified"),
        ("ds_tools/x", "lowercase letters"),
        ("Ds/x", "lowercase letters"),
        ("t/a/b", "tool name"),
        ("$goal.", "goal reference"),
        ("$goal.a.b", "goal reference"),
    ],
)
def test_rejects_malformed_tool_entries(entry: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        LifecycleSchema.model_validate(_raw(roles={"r.a": {"tools": [entry]}}))


def test_rejects_a_tool_listed_twice_in_a_role() -> None:
    with pytest.raises(ValidationError, match="more than once"):
        LifecycleSchema.model_validate(_raw(roles={"r.a": {"tools": ["t/x", "t/x"]}}))


def test_rejects_a_goal_list_in_an_engine_role() -> None:
    roles = {"r.a": {"tools": []}, "r.e": {"kind": "engine", "tools": ["$goal.x"]}}
    with pytest.raises(ValidationError, match="engine role cannot name a goal"):
        LifecycleSchema.model_validate(_raw(roles=roles))


def test_rejects_unknown_model_tiers() -> None:
    with pytest.raises(ValidationError, match="unknown model tier 'huge'"):
        LifecycleSchema.model_validate(_raw(phases=[_phase(model_tier="huge")]))
    with pytest.raises(ValidationError, match="default_model_tier"):
        LifecycleSchema.model_validate(_raw(default_model_tier="huge"))


def test_rejects_success_in_the_budget_exhausted_order() -> None:
    with pytest.raises(ValidationError, match="last resort"):
        LifecycleSchema.model_validate(_raw(budget_exhausted_triggers=["data_issue", "success"]))


def test_rejects_non_positive_budgets() -> None:
    with pytest.raises(ValidationError, match="greater than 0"):
        LifecycleSchema.model_validate(_raw(phases=[_phase(budgets={"tool_calls": 0})]))


def test_rejects_duplicate_yaml_keys() -> None:
    text = SAMPLE_YAML.replace(
        "  test.b: { tools: [t/tool_b] }",
        "  test.b: { tools: [t/tool_b] }\n  test.a: { tools: [t/all] }",
    )
    with pytest.raises(ConstructorError, match="duplicate key 'test.a'"):
        parse_lifecycle(text)


def test_unquoted_on_is_a_key_not_a_boolean() -> None:
    schema = parse_lifecycle(SAMPLE_YAML.replace('"on"', "on"))
    assert schema.get_phase("PhaseB").triggers == ("success", "failure")


def test_yaml_booleans_are_only_true_and_false() -> None:
    schema = parse_lifecycle(SAMPLE_YAML + "domain_config: { a: yes, b: true, c: False }\n")
    assert dict(schema.domain_config) == {"a": "yes", "b": True, "c": False}


def test_rejects_unhashable_yaml_keys() -> None:
    with pytest.raises(ConstructorError, match="unhashable key"):
        parse_lifecycle(SAMPLE_YAML + "domain_config: { ? [a, b] : 1 }\n")


def test_rejects_a_success_trigger_no_phase_declares() -> None:
    with pytest.raises(ValidationError, match="no phase declares the success trigger 'done'"):
        LifecycleSchema.model_validate(_raw(success_trigger="done"))


def test_rejects_a_budget_exhausted_trigger_no_phase_declares() -> None:
    with pytest.raises(ValidationError, match=r"no phase declares: \['data_isue'\]"):
        LifecycleSchema.model_validate(_raw(budget_exhausted_triggers=["data_isue"]))


def test_yaml_dates_stay_strings() -> None:
    schema = parse_lifecycle(SAMPLE_YAML + "domain_config: { cutoff: 2026-01-01 }\n")
    assert dict(schema.domain_config) == {"cutoff": "2026-01-01"}


def _two_exits(**overrides: Any) -> dict[str, Any]:
    transitions = [
        {"on": "success", "target": None},
        {"on": "data_issue", "target": "A"},
        {"on": "another_pass", "target": "A"},
    ]
    return _raw(phases=[_phase(transitions=transitions)], **overrides)


def test_the_rejected_finish_trigger_defaults_to_the_budget_exhausted_one() -> None:
    schema = LifecycleSchema.model_validate(_two_exits(budget_exhausted_triggers=["another_pass"]))
    assert schema.rejected_finish_trigger("A") == "another_pass"
    chosen = LifecycleSchema.model_validate(
        _two_exits(
            budget_exhausted_triggers=["another_pass"], rejected_finish_triggers=["data_issue"]
        )
    )
    assert chosen.rejected_finish_trigger("A") == "data_issue"
    # An empty order is the phase's first non-success trigger, as for a budget.
    empty = LifecycleSchema.model_validate(
        _two_exits(budget_exhausted_triggers=["another_pass"], rejected_finish_triggers=[])
    )
    assert empty.rejected_finish_trigger("A") == "data_issue"


def test_the_rejected_finish_order_is_checked_as_the_budget_exhausted_one_is() -> None:
    with pytest.raises(ValidationError, match="rejected_finish_triggers must not name"):
        LifecycleSchema.model_validate(_two_exits(rejected_finish_triggers=["success"]))
    with pytest.raises(ValidationError, match=r"rejected_finish_triggers names triggers"):
        LifecycleSchema.model_validate(_two_exits(rejected_finish_triggers=["data_isue"]))
