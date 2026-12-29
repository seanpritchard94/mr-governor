"""The policy model: which role may list and call which qualified tools.

The policy compiler (2.2) turns it into gateway rules, and the testkit's fake
gateway (0.6) enforces it in process. It is plain data with pure queries:

- A role maps to a set of qualified tools. Agent roles are assigned to
  phases; engine roles (`kind: engine`) are held only by the engine.
- The `deny` overlay (a phase token's `deny` claim) can only narrow a role:
  the effective tools are the role's tools minus the overlay.
- The reserved `catalog` role may list every catalog tool and call none.
- `risky` tools (the domain's marks, plan 6.7) get a decision-model check on
  every call at G4. The mark grants nothing and denies nothing by itself.
- An unknown role holds nothing, as at the gateway, where no rule matches it.
"""

import re
from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from governor_core.policy.names import QualifiedTool

CATALOG_ROLE = "catalog"
"""The reserved role that lists every tool and calls none (architecture 7.1, 7.2)."""

ROLE_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*")
"""Role names. They land in token claims and in compiled rules, so they stay plain."""


class RoleKind(StrEnum):
    AGENT = "agent"
    ENGINE = "engine"


class Action(StrEnum):
    """What a caller asks of a tool: to see it in `tools/list`, or to call it."""

    LIST = "list"
    CALL = "call"


def check_role_name(name: str) -> str:
    if not ROLE_PATTERN.fullmatch(name):
        msg = f"role name {name!r} may hold only lowercase letters, digits, '.', '_' and '-'"
        raise ValueError(msg)
    return name


class Role(BaseModel):
    """A plain role: a name, a kind and the qualified tools it holds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    kind: RoleKind
    tools: frozenset[QualifiedTool]

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        check_role_name(value)
        if value == CATALOG_ROLE:
            msg = f"{CATALOG_ROLE!r} is reserved for the core's catalog role"
            raise ValueError(msg)
        return value


def build_engine_role(
    name: str,
    *,
    listed: Iterable[QualifiedTool],
    control_plane: Iterable[QualifiedTool],
    declared: Iterable[QualifiedTool],
) -> Role:
    """An engine role: the tools its lifecycle entry lists, the core's
    control-plane tools and the tools the domain's `EnginePolicy` declares."""
    tools = frozenset(listed) | frozenset(control_plane) | frozenset(declared)
    return Role(name=name, kind=RoleKind.ENGINE, tools=tools)


class PolicyModel(BaseModel):
    """Every plain role, the catalog the `catalog` role may list, and the
    catalog tools marked risky."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    roles: Mapping[str, Role]
    catalog: frozenset[QualifiedTool]
    risky: frozenset[QualifiedTool] = frozenset()

    @model_validator(mode="after")
    def _keys_match(self) -> Self:
        for key, role in self.roles.items():
            if key != role.name:
                msg = f"role {role.name!r} is filed under {key!r}"
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _risky_in_catalog(self) -> Self:
        unknown = sorted(str(t) for t in self.risky - self.catalog)
        if unknown:
            msg = f"risky tools the catalog does not list: {unknown}"
            raise ValueError(msg)
        return self

    def role_names(self) -> frozenset[str]:
        return frozenset(self.roles)

    def visible_tools(
        self, role: str, deny: Iterable[QualifiedTool] = ()
    ) -> frozenset[QualifiedTool]:
        """The tools `tools/list` shows a token with this role and `deny` claim."""
        if role == CATALOG_ROLE:
            return self.catalog - frozenset(deny)
        return self.callable_tools(role, deny)

    def callable_tools(
        self, role: str, deny: Iterable[QualifiedTool] = ()
    ) -> frozenset[QualifiedTool]:
        """The tools a token with this role and `deny` claim may call."""
        held = self.roles.get(role)
        if held is None:
            return frozenset()
        return held.tools - frozenset(deny)

    def allows(
        self,
        role: str,
        tool: QualifiedTool,
        action: Action = Action.CALL,
        deny: Iterable[QualifiedTool] = (),
    ) -> bool:
        tools = (
            self.visible_tools(role, deny)
            if action is Action.LIST
            else self.callable_tools(role, deny)
        )
        return tool in tools
