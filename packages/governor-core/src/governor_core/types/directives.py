"""Backtrack directives: what a backtracking visit asks of the phase it re-enters.

Ported from GOVERNOR's ``TransitionDirective``. Tool names are qualified
(``target/tool``), because a directive's ``forbidden_tools`` become a phase
token's ``deny`` claim, which the policy model reads (review queue, 0.5 item 9).
The ``hypothesis`` and ``rationale`` are model-written text: prompt assembly
must present them with :attr:`~governor_core.types.messages.Source.MODEL`.
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from governor_core.policy.names import QualifiedTool

__all__ = ["BacktrackDirective"]


class BacktrackDirective(BaseModel):
    """Binds the re-entered phase: tools it must call, and tools it may not."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis: str = ""
    required_tools: frozenset[QualifiedTool] = frozenset()
    forbidden_tools: frozenset[QualifiedTool] = frozenset()
    rationale: str = ""

    def required_within(self, tools: frozenset[QualifiedTool]) -> BacktrackDirective:
        """This directive with ``required_tools`` cut to ``tools``: what a phase that can call
        only ``tools`` is able to honour (decision record 0027). Returns ``self`` when
        nothing is cut."""
        if self.required_tools <= tools:
            return self
        return self.model_copy(update={"required_tools": self.required_tools & tools})

    @model_validator(mode="after")
    def _disjoint(self) -> Self:
        both = self.required_tools & self.forbidden_tools
        if both:
            names = ", ".join(sorted(str(t) for t in both))
            raise ValueError(f"a tool cannot be both required and forbidden: {names}")
        return self
