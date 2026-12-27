"""The example domain's progress signal: the best draft score of a visit.

It reads the structured ``score`` of each successful ``score_draft`` result,
so the core's stagnation and plateau checks work here as they do for data
science's metrics, with no metric name in the core (architecture 7.8).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from governor_core.engine.progress import Better, Progress, StagnationRule
from governor_core.events import ToolCalled
from governor_example.gates import BACKTRACK_TRIGGER
from governor_example.tools import SCORE_DRAFT

__all__ = ["DraftScoreSignal", "draft_scores"]


def draft_scores(events: Sequence[ToolCalled]) -> list[float]:
    """Every finite ``score`` that a successful ``score_draft`` call returned, in order."""
    scores: list[float] = []
    for event in events:
        if event.tool != str(SCORE_DRAFT) or event.is_error or not event.structured_content:
            continue
        value = event.structured_content.get("score")
        # bool is an int: a True score is not a number of facts covered.
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
            scores.append(float(value))
    return scores


class DraftScoreSignal:
    """Higher is better. A ``below_threshold`` exit without a better score is a barren trip."""

    def __init__(self, rule: StagnationRule | None = None) -> None:
        self._rule = rule or StagnationRule(triggers=frozenset({BACKTRACK_TRIGGER}))

    @property
    def stagnation(self) -> StagnationRule:
        return self._rule

    def score(self, events: Sequence[ToolCalled]) -> Progress | None:
        scores = draft_scores(events)
        return Progress(value=max(scores), better=Better.HIGHER) if scores else None
