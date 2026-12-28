"""The research domain's progress signal: the best answer score of a visit.

It reads the structured ``score`` of each successful ``check_answer`` result,
so the core's stagnation and plateau checks work here as they do for data
science's metrics, with no metric name in the core (architecture 7.8). Only
Review visits call ``check_answer``, so only they are scored; a Draft visit
that exits ``needs_evidence`` has no score and counts as a barren trip,
which is intended (research-domain spec section 6).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from governor_core.engine.progress import Better, Progress, StagnationRule
from governor_core.events import ToolCalled
from governor_example.gates import NEEDS_EVIDENCE, REVISE
from governor_example.library import CHECK_ANSWER

__all__ = ["AnswerScoreSignal", "answer_scores"]


def answer_scores(events: Sequence[ToolCalled]) -> list[float]:
    """Every finite ``score`` that a successful ``check_answer`` call returned, in order."""
    scores: list[float] = []
    for event in events:
        if event.tool != str(CHECK_ANSWER) or event.is_error or not event.structured_content:
            continue
        value = event.structured_content.get("score")
        # bool is an int: a True score is not a measure of the answer.
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
            scores.append(float(value))
    return scores


class AnswerScoreSignal:
    """Higher is better. A ``revise`` or ``needs_evidence`` exit without a better score is barren."""

    def __init__(self, rule: StagnationRule | None = None) -> None:
        self._rule = rule or StagnationRule(triggers=frozenset({REVISE, NEEDS_EVIDENCE}))

    @property
    def stagnation(self) -> StagnationRule:
        return self._rule

    def score(self, events: Sequence[ToolCalled]) -> Progress | None:
        scores = answer_scores(events)
        return Progress(value=max(scores), better=Better.HIGHER) if scores else None
