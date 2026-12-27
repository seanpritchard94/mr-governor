"""The tools a policy may name, as a domain's manifest or the pinned catalog lists them.

This is the minimal input the policy model validates against. The domain
manifest (Phase 1) and the pinned tool catalog (6.6) will both produce it.
"""

from collections.abc import Iterable
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from governor_core.policy.names import QualifiedTool


class CatalogTool(BaseModel):
    """One known tool. `engine_only` tools may be granted only to engine roles."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: QualifiedTool
    engine_only: bool = False


class ToolCatalog(BaseModel):
    """Every tool the domain's targets serve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tools: tuple[CatalogTool, ...]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        seen: set[QualifiedTool] = set()
        for entry in self.tools:
            if entry.name in seen:
                msg = f"tool {entry.name} is listed twice"
                raise ValueError(msg)
            seen.add(entry.name)
        return self

    @classmethod
    def of(cls, tools: Iterable[str], *, engine_only: Iterable[str] = ()) -> Self:
        """Build a catalog from qualified names, for tests and simple manifests."""
        entries = [CatalogTool(name=QualifiedTool.parse(t)) for t in tools]
        entries += [CatalogTool(name=QualifiedTool.parse(t), engine_only=True) for t in engine_only]
        return cls(tools=tuple(entries))

    def names(self) -> frozenset[QualifiedTool]:
        return frozenset(entry.name for entry in self.tools)

    def engine_only(self) -> frozenset[QualifiedTool]:
        return frozenset(entry.name for entry in self.tools if entry.engine_only)
