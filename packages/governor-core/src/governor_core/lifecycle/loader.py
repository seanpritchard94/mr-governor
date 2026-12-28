"""Load a `lifecycle.yaml` and resolve it into plain roles and a policy model.

Loading is two steps, because the core cannot read the domain's opaque
`domain_config`:

1. `load_lifecycle` (or `parse_lifecycle`) reads the YAML into a
   `LifecycleSchema`, which checks everything the file alone can show.
2. The domain validates `domain_config` with its own model and hands the core
   its goals' tool lists. `resolve_lifecycle` then expands every role that
   names a goal list into one plain role per goal (`<role>.<goal>`), builds the
   engine roles, checks every role against the tool catalog, and returns a
   `ResolvedLifecycle`. From there on, the policy compiler and the tokens see
   only plain roles.
"""

import re
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from governor_core.lifecycle.schema import Budgets, LifecycleSchema, RoleSpec
from governor_core.policy.catalog import ToolCatalog
from governor_core.policy.model import (
    PolicyModel,
    Role,
    RoleKind,
    build_engine_role,
)
from governor_core.policy.names import QualifiedTool

GOAL_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")
"""Goal names: a role name segment, so no '.' (`<role>.<goal>` stays unambiguous)."""

type GoalToolLists = Mapping[str, Mapping[str, Sequence[str]]]
"""Goal name, then list name (as `$goal.<list>` names it), then qualified tool names."""


class LifecycleError(ValueError):
    """The lifecycle is invalid against the domain's goals or tool catalog."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("invalid lifecycle:\n" + "\n".join(f"- {p}" for p in self.problems))


class UnknownGoalError(LookupError):
    """A goal-dependent phase was asked for a goal the domain does not declare."""


class EngineGrants(BaseModel):
    """What engine roles hold beyond their lifecycle entry.

    `control_plane` is the core's control-plane tools; `declared` is what the
    domain's `EnginePolicy` declares it calls (that interface is plan 0.4, so
    the tools arrive here as data). Both go to every engine role.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    control_plane: frozenset[QualifiedTool] = frozenset()
    declared: frozenset[QualifiedTool] = frozenset()


# ----- YAML ---------------------------------------------------------------------


_BOOL_TAG = "tag:yaml.org,2002:bool"
_TIMESTAMP_TAG = "tag:yaml.org,2002:timestamp"


class _LifecycleLoader(yaml.SafeLoader):
    """A safe loader with two changes for policy input.

    - A repeated mapping key is an error. PyYAML keeps the last of two equal
      keys, so a second `ds.cleaning:` entry would silently replace the first
      role.
    - Only `true` and `false` (any case) are booleans, as in YAML 1.2. PyYAML
      follows YAML 1.1, where `on`, `off`, `yes` and `no` are booleans too, so
      an unquoted transition key `on:` would become `True`.
    - Dates and times stay strings, as in YAML 1.2's core schema, so
      `domain_config` holds only JSON values and the domain's model parses them.
    """

    yaml_implicit_resolvers = {
        first: [
            (tag, regexp) for tag, regexp in resolvers if tag not in (_BOOL_TAG, _TIMESTAMP_TAG)
        ]
        for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }


_LifecycleLoader.add_implicit_resolver(
    _BOOL_TAG, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)


def _construct_unique_mapping(loader: _LifecycleLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    # Any: YAML keys and values are untyped until pydantic validates them.
    loader.flatten_mapping(node)
    seen: set[object] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        if not isinstance(key, Hashable):
            msg = f"found an unhashable key {key!r}"
            raise yaml.constructor.ConstructorError(None, None, msg, key_node.start_mark)
        if key in seen:
            msg = f"duplicate key {key!r}"
            raise yaml.constructor.ConstructorError(None, None, msg, key_node.start_mark)
        seen.add(key)
    return loader.construct_mapping(node, deep=True)


_LifecycleLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)

StrictYamlLoader = _LifecycleLoader
"""The same loader for other policy input, such as the model catalog."""


def parse_lifecycle(text: str) -> LifecycleSchema:
    """Parse lifecycle YAML into a validated `LifecycleSchema`."""
    raw = yaml.load(text, Loader=_LifecycleLoader)  # a SafeLoader subclass
    return LifecycleSchema.model_validate(raw)


def load_lifecycle(path: Path) -> LifecycleSchema:
    """Read a `lifecycle.yaml` file into a validated `LifecycleSchema`."""
    return parse_lifecycle(path.read_text(encoding="utf-8"))


# ----- resolution ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResolvedLifecycle:
    """A lifecycle with plain roles only, checked against the tool catalog."""

    schema: LifecycleSchema
    policy: PolicyModel
    goals: frozenset[str]

    def phase_role(self, phase_id: str, goal: str | None = None) -> str:
        """The plain role a visit to this phase runs as, for the run's goal."""
        phase = self.schema.get_phase(phase_id)
        if not self.schema.roles[phase.role].goal_lists:
            return phase.role
        if goal is None:
            msg = f"phase {phase_id!r} depends on the run's goal, and none was given"
            raise UnknownGoalError(msg)
        if goal not in self.goals:
            msg = f"unknown goal {goal!r}; declared: {sorted(self.goals)}"
            raise UnknownGoalError(msg)
        return expanded_role_name(phase.role, goal)

    def phase_roles(self, goal: str | None = None) -> dict[str, str]:
        """Every phase's plain role for the run's goal."""
        return {p.id: self.phase_role(p.id, goal) for p in self.schema.phases}

    def role(self, name: str) -> Role:
        return self.policy.roles[name]

    def role_budgets(self) -> dict[str, Budgets]:
        """Each agent role's per-visit budgets, for the policy compiler (plan 2.2).

        A role gets the budgets of the phase that runs as it (over the
        lifecycle's phase defaults); a goal role gets them for every goal.
        When phases share a role, each limit is the loosest of theirs (no
        limit if any has none), so the gateway never refuses a call that the
        phase's own budget allows: the engine's refresh check stays the
        binding control (decision record 0001).
        """
        found: dict[str, list[Budgets]] = {}
        goals: tuple[str | None, ...] = tuple(sorted(self.goals)) or (None,)
        for phase in self.schema.phases:
            budgets = self.schema.phase_budgets(phase.id)
            spec = self.schema.roles[phase.role]
            for goal in goals if spec.goal_lists else (None,):
                found.setdefault(self.phase_role(phase.id, goal), []).append(budgets)
        return {role: _loosest(limits) for role, limits in sorted(found.items())}


def _loosest(limits: Sequence[Budgets]) -> Budgets:
    merged: dict[str, float | int] = {}
    for field in Budgets.model_fields:
        values = [getattr(budget, field) for budget in limits]
        if all(value is not None for value in values):
            merged[field] = max(values)
    return Budgets.model_validate(merged)


def expanded_role_name(role: str, goal: str) -> str:
    return f"{role}.{goal}"


def resolve_lifecycle(
    schema: LifecycleSchema,
    *,
    catalog: ToolCatalog,
    goal_tools: GoalToolLists | None = None,
    engine: EngineGrants | None = None,
) -> ResolvedLifecycle:
    """Expand goal roles, build engine roles and validate every role.

    Raises `LifecycleError` listing every problem found: an unknown tool, an
    agent role holding an `engine_only` or control-plane tool, a goal list a
    role names but a goal lacks, or an expanded role name that collides.
    """
    goal_tools = goal_tools or {}
    engine = engine or EngineGrants()
    problems: list[str] = []
    goals = _check_goals(goal_tools, problems)

    roles: dict[str, Role] = {}
    for name, spec in schema.roles.items():
        for role in _expand(name, spec, goal_tools, goals, engine, problems):
            if role.name in roles:
                problems.append(
                    f"role {role.name!r} is declared and also produced by goal expansion"
                )
            roles[role.name] = role

    if not any(r.kind is RoleKind.ENGINE for r in roles.values()) and (
        engine.control_plane or engine.declared
    ):
        problems.append("engine tools were granted, but the lifecycle declares no engine role")

    _check_tools(roles, catalog, engine, problems)
    if problems:
        raise LifecycleError(problems)
    policy = PolicyModel(roles=roles, catalog=catalog.names(), risky=catalog.risky())
    return ResolvedLifecycle(schema=schema, policy=policy, goals=goals)


def _check_goals(goal_tools: GoalToolLists, problems: list[str]) -> frozenset[str]:
    """The goals whose names can end a role name; the others become problems."""
    valid: set[str] = set()
    for goal in goal_tools:
        if not GOAL_PATTERN.fullmatch(goal):
            problems.append(
                f"goal {goal!r} may hold only lowercase letters, digits, '_' and '-' "
                "(it becomes the last segment of a role name)"
            )
        else:
            valid.add(goal)
    return frozenset(valid)


def _expand(
    name: str,
    spec: RoleSpec,
    goal_tools: GoalToolLists,
    goals: frozenset[str],
    engine: EngineGrants,
    problems: list[str],
) -> list[Role]:
    if spec.kind is RoleKind.ENGINE:
        return [
            build_engine_role(
                name,
                listed=spec.plain_tools,
                control_plane=engine.control_plane,
                declared=engine.declared,
            )
        ]
    if not spec.goal_lists:
        return [Role(name=name, kind=RoleKind.AGENT, tools=spec.plain_tools)]
    if not goals:
        problems.append(
            f"role {name!r} names goal lists {list(spec.goal_lists)}, but the domain declares no goals"
        )
        return []
    expanded = []
    for goal in sorted(goals):
        tools = set(spec.plain_tools)
        for list_name in spec.goal_lists:
            listed = goal_tools[goal].get(list_name)
            if listed is None:
                problems.append(f"role {name!r}: goal {goal!r} has no tool list {list_name!r}")
                continue
            tools |= _parse_tools(listed, f"goal {goal!r} list {list_name!r}", problems)
        expanded.append(
            Role(name=expanded_role_name(name, goal), kind=RoleKind.AGENT, tools=frozenset(tools))
        )
    return expanded


def _parse_tools(names: Sequence[str], where: str, problems: list[str]) -> set[QualifiedTool]:
    parsed: set[QualifiedTool] = set()
    for text in names:
        try:
            parsed.add(QualifiedTool.parse(text))
        except ValidationError as err:
            problems.append(f"{where}: {err.errors()[0]['msg']}")
    return parsed


def _check_tools(
    roles: Mapping[str, Role], catalog: ToolCatalog, engine: EngineGrants, problems: list[str]
) -> None:
    known = catalog.names()
    engine_only = catalog.engine_only() | engine.control_plane
    for role in sorted(roles.values(), key=lambda r: r.name):
        for tool in sorted(role.tools - known, key=str):
            problems.append(f"role {role.name!r}: unknown tool {tool}")
        if role.kind is RoleKind.AGENT:
            for tool in sorted(role.tools & engine_only, key=str):
                problems.append(f"agent role {role.name!r} holds engine-only tool {tool}")
