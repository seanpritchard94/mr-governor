"""The research domain's phase gates (research-domain spec section 6).

- :class:`NoEvidenceGate` ends a Draft visit as soon as ``write_answer``
  refuses with ``no_evidence``: the answer cannot improve until a Gather
  visit saves some, so the gate backtracks with ``needs_evidence`` and a
  directive that requires ``save_evidence`` there.
- :class:`QuoteFailureGate` nudges a Gather visit after
  :data:`QUOTE_FAILURE_LIMIT` ``quote_not_found`` refusals: it injects a
  message telling the agent to copy quotes from the fetched text exactly. A
  nudge, not an exit, and only once per visit.

Both read structured refusal codes only, never message text (architecture
7.8). Like every gate they steer quality and are not security controls.
"""

from __future__ import annotations

from typing import ClassVar

from governor_core.hooks import (
    CONTINUE,
    AfterTool,
    BaseGate,
    Exit,
    GateDecision,
    Inject,
    RuntimeCapability,
)
from governor_core.types.directives import BacktrackDirective
from governor_core.types.messages import Section, Source
from governor_example.library import NO_EVIDENCE, QUOTE_NOT_FOUND, SAVE_EVIDENCE, WRITE_ANSWER

__all__ = [
    "NEEDS_EVIDENCE",
    "QUOTE_FAILURE_LIMIT",
    "REVISE",
    "NoEvidenceGate",
    "QuoteFailureGate",
]

NEEDS_EVIDENCE = "needs_evidence"
"""Draft's and Review's way back to Gather."""
REVISE = "revise"
"""Review's way back to Draft."""
QUOTE_FAILURE_LIMIT = 3


class NoEvidenceGate(BaseGate):
    """Backtrack to Gather when ``write_answer`` refuses with ``no_evidence``."""

    emits: ClassVar[frozenset[RuntimeCapability]] = frozenset({RuntimeCapability.FORCED_EXIT})

    @property
    def name(self) -> str:
        return "example.no-evidence"

    def after_tool(self, event: AfterTool) -> GateDecision:
        if event.call.name != str(WRITE_ANSWER) or event.result.refusal_code != NO_EVIDENCE:
            return CONTINUE
        if NEEDS_EVIDENCE not in event.context.triggers:
            return CONTINUE
        return Exit(
            trigger=NEEDS_EVIDENCE,
            directive=BacktrackDirective(
                required_tools=frozenset({SAVE_EVIDENCE}),
                rationale="The answer was refused because no evidence had been saved to cite.",
            ),
            reason="write_answer refused: no evidence",
        )


class QuoteFailureGate(BaseGate):
    """After repeated ``quote_not_found`` refusals in one visit, tell the agent to copy exactly.

    Holds one visit's count, so the pack makes a fresh instance per visit.
    """

    emits: ClassVar[frozenset[RuntimeCapability]] = frozenset({RuntimeCapability.INJECT})

    def __init__(self, limit: int = QUOTE_FAILURE_LIMIT) -> None:
        self._limit = limit
        self._failures = 0

    @property
    def name(self) -> str:
        return "example.quote-failures"

    def after_tool(self, event: AfterTool) -> GateDecision:
        if event.call.name != str(SAVE_EVIDENCE) or event.result.refusal_code != QUOTE_NOT_FOUND:
            return CONTINUE
        self._failures += 1
        if self._failures != self._limit:
            return CONTINUE
        return Inject(
            sections=(
                Section(
                    text=(
                        f"{self._failures} quotes were refused because the library's copy of the "
                        "document does not contain them. Copy each quote exactly from the "
                        "fetched text, without paraphrasing, joining sentences or changing "
                        "numbers; case and spacing do not matter."
                    ),
                    source=Source.GATE,
                    key="example.quote_failures",
                ),
            )
        )
