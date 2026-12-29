"""The tools a policy may name, as a domain's manifest or the pinned catalog lists them.

This is the minimal input the policy model validates against. The domain
manifest (Phase 1) and the pinned tool catalog (6.6) will both produce it.
"""

from collections.abc import Iterable
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from governor_core.policy.names import QualifiedTool


class CatalogTool(BaseModel):
    """One known tool. `engine_only` tools may be granted only to engine roles.

    A `risky` tool's calls also get a decision-model check at G4 (plan 6.7,
    architecture 7.6): the domain pack marks them, the policy compiler names
    them in the gateway's MCP guardrail hook metadata, and guard-service
    screens each call to one. The mark adds a check; it never grants a tool.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: QualifiedTool
    engine_only: bool = False
    risky: bool = False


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
    def of(
        cls, tools: Iterable[str], *, engine_only: Iterable[str] = (), risky: Iterable[str] = ()
    ) -> Self:
        """Build a catalog from qualified names, for tests and simple manifests."""
        entries = [CatalogTool(name=QualifiedTool.parse(t)) for t in tools]
        entries += [CatalogTool(name=QualifiedTool.parse(t), engine_only=True) for t in engine_only]
        return cls(tools=tuple(entries)).marked_risky(QualifiedTool.parse(t) for t in risky)

    def names(self) -> frozenset[QualifiedTool]:
        return frozenset(entry.name for entry in self.tools)

    def engine_only(self) -> frozenset[QualifiedTool]:
        return frozenset(entry.name for entry in self.tools if entry.engine_only)

    def risky(self) -> frozenset[QualifiedTool]:
        """The tools whose calls get G4's decision-model check (plan 6.7)."""
        return frozenset(entry.name for entry in self.tools if entry.risky)

    def marked_risky(self, tools: Iterable[QualifiedTool]) -> Self:
        """This catalog with ``tools`` marked risky (and every earlier mark kept).

        Raises ``ValueError`` for a tool the catalog does not list, so a
        misspelt mark fails when the pack loads instead of leaving the tool
        it meant unchecked.
        """
        marked = frozenset(tools)
        unknown = sorted(str(t) for t in marked - self.names())
        if unknown:
            msg = f"risky tools the catalog does not list: {unknown}"
            raise ValueError(msg)
        return self.model_copy(
            update={
                "tools": tuple(
                    entry.model_copy(update={"risky": True}) if entry.name in marked else entry
                    for entry in self.tools
                )
            }
        )
