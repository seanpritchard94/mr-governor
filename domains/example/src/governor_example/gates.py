"""The example domain's phase gate.

:class:`NoNotesGate` ends a visit as soon as ``write_draft`` refuses for
want of notes: the draft cannot improve until a Collect visit adds some, so
the gate backtracks with a directive that requires ``add_note`` there. It
reads the structured refusal code, never the message text (architecture
7.8). Like every gate it steers quality and is not a security control.
"""

from __future__ import annotations

from typing import ClassVar

from governor_core.hooks import CONTINUE, AfterTool, BaseGate, Exit, GateDecision, RuntimeCapability
from governor_core.types.directives import BacktrackDirective
from governor_example.tools import ADD_NOTE, NO_NOTES, WRITE_DRAFT

__all__ = ["BACKTRACK_TRIGGER", "NoNotesGate"]

BACKTRACK_TRIGGER = "below_threshold"
"""The Write phase's way back to Collect."""


class NoNotesGate(BaseGate):
    """Backtrack to collect notes when ``write_draft`` refuses with ``no_notes``."""

    emits: ClassVar[frozenset[RuntimeCapability]] = frozenset({RuntimeCapability.FORCED_EXIT})

    @property
    def name(self) -> str:
        return "example.no-notes"

    def after_tool(self, event: AfterTool) -> GateDecision:
        if event.call.name != str(WRITE_DRAFT) or event.result.refusal_code != NO_NOTES:
            return CONTINUE
        if BACKTRACK_TRIGGER not in event.context.triggers:
            return CONTINUE
        return Exit(
            trigger=BACKTRACK_TRIGGER,
            directive=BacktrackDirective(
                required_tools=frozenset({ADD_NOTE}),
                rationale="The draft was refused because there were no notes to draft from.",
            ),
            reason="write_draft refused: no notes",
        )
