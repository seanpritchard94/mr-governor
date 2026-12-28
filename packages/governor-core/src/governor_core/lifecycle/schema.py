"""The core lifecycle schema, as a domain's `lifecycle.yaml` declares it.

Ported from GOVERNOR's `governor_common/lifecycle.py`, with these changes:

- A phase names a role instead of listing `allowed_tools`; roles are declared
  once, with qualified tool names (architecture 7.1).
- `GoalConfig` is gone. Goal tool lists live in the domain's own
  `domain_config`, which the core keeps opaque and the domain validates with
  its own model (architecture 7.8). A role refers to a goal's list as
  `$goal.<list>`, and `resolve_lifecycle` expands it.
- Budgets (turns, tool calls, cost and a deadline) generalize GOVERNOR's
  per-phase `max_tool_calls`; the backtrack cap comes from GOVERNOR's
  `LoopGuard`; phases name a model tier; and one order of preference picks the
  trigger of a budget-exhausted exit (architecture 7.7).
"""

import re
from collections.abc import Mapping
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PositiveFloat,
    PositiveInt,
    StringConstraints,
    field_validator,
    model_validator,
)

from governor_core.lifecycle.triggers import choose_budget_exhausted_trigger
from governor_core.policy.model import CATALOG_ROLE, RoleKind, check_role_name
from governor_core.policy.names import QualifiedTool

type PhaseId = Annotated[str, StringConstraints(min_length=1)]
type Trigger = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
type TierName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]*$")]

GOAL_REF_PREFIX = "$goal."
GOAL_REF_PATTERN = re.compile(r"\$goal\.([a-z_][a-z0-9_]*)")
"""A role entry naming a goal's tool list, such as `$goal.modeling_tools`."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Transition(_Frozen):
    """One edge of the phase graph. A `None` target ends the run."""

    on: Trigger
    target: PhaseId | None = None


class Budgets(_Frozen):
    """Limits for one phase visit, or for the whole run. `None` means no limit."""

    turns: PositiveInt | None = None
    tool_calls: PositiveInt | None = None
    cost_usd: PositiveFloat | None = None
    deadline_seconds: PositiveFloat | None = None

    def over(self, defaults: Budgets) -> Budgets:
        """These budgets, with each unset field taken from `defaults`."""
        mine = self.model_dump(exclude_none=True)
        return Budgets.model_validate({**defaults.model_dump(exclude_none=True), **mine})


class LifecycleBudgets(_Frozen):
    phase: Budgets = Budgets()
    """Defaults for every phase visit; a phase's own `budgets` override them."""
    run: Budgets = Budgets()
    """Limits for the whole run."""


class RoleSpec(_Frozen):
    """A role as declared: qualified tools, plus any `$goal.<list>` references."""

    kind: RoleKind = RoleKind.AGENT
    tools: tuple[str, ...] = ()

    @field_validator("tools")
    @classmethod
    def _check_entries(cls, entries: tuple[str, ...]) -> tuple[str, ...]:
        for entry in entries:
            if entry.startswith(GOAL_REF_PREFIX):
                if not GOAL_REF_PATTERN.fullmatch(entry):
                    msg = f"goal reference {entry!r} must look like '$goal.<list_name>'"
                    raise ValueError(msg)
            else:
                QualifiedTool.parse(entry)
        if len(set(entries)) != len(entries):
            msg = f"tools are listed more than once: {list(entries)}"
            raise ValueError(msg)
        return entries

    @model_validator(mode="after")
    def _engine_roles_are_plain(self) -> Self:
        if self.kind is RoleKind.ENGINE and self.goal_lists:
            msg = "an engine role cannot name a goal's tool list"
            raise ValueError(msg)
        return self

    @property
    def goal_lists(self) -> tuple[str, ...]:
        """The goal list names this role refers to, in declared order."""
        found = (GOAL_REF_PATTERN.fullmatch(entry) for entry in self.tools)
        return tuple(m.group(1) for m in found if m)

    @property
    def plain_tools(self) -> frozenset[QualifiedTool]:
        return frozenset(
            QualifiedTool.parse(entry)
            for entry in self.tools
            if not entry.startswith(GOAL_REF_PREFIX)
        )


class Phase(_Frozen):
    """One node of the lifecycle graph."""

    id: PhaseId
    role: str
    prompt: str
    transitions: tuple[Transition, ...] = Field(min_length=1)
    model_tier: TierName | None = None
    budgets: Budgets = Budgets()

    @model_validator(mode="after")
    def _unique_triggers(self) -> Self:
        triggers = self.triggers
        if len(set(triggers)) != len(triggers):
            msg = f"phase {self.id!r} declares a trigger twice: {list(triggers)}"
            raise ValueError(msg)
        return self

    @property
    def triggers(self) -> tuple[str, ...]:
        return tuple(t.on for t in self.transitions)


class LifecycleSchema(_Frozen):
    """A domain's lifecycle, before goal expansion (see `resolve_lifecycle`)."""

    domain: str
    initial_phase: PhaseId
    phases: tuple[Phase, ...] = Field(min_length=1)
    roles: Mapping[str, RoleSpec]
    model_tiers: tuple[TierName, ...] = Field(min_length=1)
    default_model_tier: TierName
    budgets: LifecycleBudgets = LifecycleBudgets()
    max_backtracks: PositiveInt = 3
    """How often the run may take the same backtrack edge (from, to), as GOVERNOR's `LoopGuard`."""
    success_trigger: Trigger = "success"
    budget_exhausted_triggers: tuple[Trigger, ...] = ()
    """Order of preference for the trigger a budget-exhausted visit ends with."""
    rejected_finish_triggers: tuple[Trigger, ...] | None = None
    """Order of preference for the trigger a visit ends with when the runtime
    keeps rejecting its finish calls (``RejectedFinishGate``, record 0027).
    Unset, it is ``budget_exhausted_triggers``: the visit's failure exit."""
    domain_config: Mapping[str, JsonValue] = {}
    """Opaque to the core; the domain validates it with `domain_config_as`."""

    @field_validator("roles")
    @classmethod
    def _check_role_names(cls, roles: Mapping[str, RoleSpec]) -> Mapping[str, RoleSpec]:
        for name in roles:
            check_role_name(name)
            if name == CATALOG_ROLE:
                msg = f"{CATALOG_ROLE!r} is reserved for the core's catalog role"
                raise ValueError(msg)
        return roles

    @model_validator(mode="after")
    def _validate(self) -> Self:
        self._validate_phase_graph()
        self._validate_roles()
        self._validate_tiers()
        self._validate_trigger_order()
        return self

    def _validate_phase_graph(self) -> None:
        ids = [p.id for p in self.phases]
        if len(set(ids)) != len(ids):
            msg = f"phase ids repeat: {ids}"
            raise ValueError(msg)
        if self.initial_phase not in ids:
            msg = f"initial_phase {self.initial_phase!r} does not match any defined phase id: {sorted(ids)}"
            raise ValueError(msg)
        for phase in self.phases:
            for transition in phase.transitions:
                if transition.target is not None and transition.target not in ids:
                    msg = (
                        f"Phase {phase.id!r} transition on={transition.on!r} "
                        f"references unknown target {transition.target!r}"
                    )
                    raise ValueError(msg)

    def _validate_roles(self) -> None:
        for phase in self.phases:
            spec = self.roles.get(phase.role)
            if spec is None:
                msg = f"phase {phase.id!r} names unknown role {phase.role!r}"
                raise ValueError(msg)
            if spec.kind is RoleKind.ENGINE:
                msg = f"phase {phase.id!r} is assigned engine role {phase.role!r}"
                raise ValueError(msg)
        used = {p.role for p in self.phases}
        unused = sorted(
            name
            for name, spec in self.roles.items()
            if spec.kind is RoleKind.AGENT and name not in used
        )
        if unused:
            msg = f"agent roles that no phase uses: {unused}"
            raise ValueError(msg)

    def _validate_tiers(self) -> None:
        if len(set(self.model_tiers)) != len(self.model_tiers):
            msg = f"model tiers repeat: {list(self.model_tiers)}"
            raise ValueError(msg)
        named = [("default_model_tier", self.default_model_tier)]
        named += [(f"phase {p.id!r}", p.model_tier) for p in self.phases if p.model_tier]
        for where, tier in named:
            if tier not in self.model_tiers:
                msg = (
                    f"{where} names unknown model tier {tier!r}: declared {list(self.model_tiers)}"
                )
                raise ValueError(msg)

    def _validate_trigger_order(self) -> None:
        self._check_trigger_order("budget_exhausted_triggers", self.budget_exhausted_triggers)
        if self.rejected_finish_triggers is not None:
            self._check_trigger_order("rejected_finish_triggers", self.rejected_finish_triggers)

    def _check_trigger_order(self, field: str, order: tuple[str, ...]) -> None:
        if len(set(order)) != len(order):
            msg = f"{field} repeats a trigger: {list(order)}"
            raise ValueError(msg)
        if self.success_trigger in order:
            msg = (
                f"{field} must not name the success trigger "
                f"{self.success_trigger!r}: it is the last resort"
            )
            raise ValueError(msg)
        declared = {t for p in self.phases for t in p.triggers}
        if self.success_trigger not in declared:
            # Otherwise the chooser would count the real forward trigger as a
            # non-success one, and a budget-exhausted visit could exit on it.
            msg = f"no phase declares the success trigger {self.success_trigger!r}"
            raise ValueError(msg)
        undeclared = [t for t in order if t not in declared]
        if undeclared:
            msg = f"{field} names triggers no phase declares: {undeclared}"
            raise ValueError(msg)

    # ----- queries ------------------------------------------------------------

    def get_phase(self, phase_id: str) -> Phase:
        """Return the phase with the given id, or raise `KeyError`."""
        for phase in self.phases:
            if phase.id == phase_id:
                return phase
        raise KeyError(phase_id)

    def phase_budgets(self, phase_id: str) -> Budgets:
        """The phase's budgets over the lifecycle's phase defaults."""
        return self.get_phase(phase_id).budgets.over(self.budgets.phase)

    def phase_model_tier(self, phase_id: str) -> str:
        return self.get_phase(phase_id).model_tier or self.default_model_tier

    def budget_exhausted_trigger(self, phase_id: str) -> str:
        """The trigger a visit to this phase ends with when its budget or deadline runs out."""
        return choose_budget_exhausted_trigger(
            self.get_phase(phase_id).triggers,
            preference=self.budget_exhausted_triggers,
            success_trigger=self.success_trigger,
        )

    def rejected_finish_trigger(self, phase_id: str) -> str:
        """The trigger a visit to this phase ends with when its finish calls keep being rejected.

        Chosen as the budget-exhausted trigger is, from
        ``rejected_finish_triggers`` when the domain sets it.
        """
        order = self.rejected_finish_triggers
        if order is None:
            return self.budget_exhausted_trigger(phase_id)
        return choose_budget_exhausted_trigger(
            self.get_phase(phase_id).triggers,
            preference=order,
            success_trigger=self.success_trigger,
        )

    def domain_config_as[M: BaseModel](self, model: type[M]) -> M:
        """Validate the opaque `domain_config` block with the domain's own model."""
        return model.model_validate(dict(self.domain_config))
