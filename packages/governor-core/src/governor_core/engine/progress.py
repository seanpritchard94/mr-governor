"""The domain's progress signal, and the engine's stagnation and plateau checks.

GOVERNOR's ``WorkflowEngine`` read the target metric's best value from each
phase's tool log, with metric directions guessed from name fragments
(``_is_lower_better``), and halted after three barren ``below_threshold``
exits in a row (``_MAX_STAGNATION_TRIPS``). The engine now asks the domain's
:class:`ProgressSignal` for each visit's score and direction, and the signal
names the triggers that count as a barren trip, so the core knows no metric
and no domain trigger (architecture 7.8).

The rules are GOVERNOR's:

- A visit whose score beats the run's best resets the count of barren trips.
- Otherwise a visit that exits on one of :attr:`StagnationRule.triggers`
  counts one trip. At :attr:`StagnationRule.max_trips` the run halts.
- A halt (stagnation, or the backtrack cap) lands at a *plateau ceiling*
  when the last :attr:`StagnationRule.ceiling_min_visits` scored visits all
  came within :attr:`StagnationRule.ceiling_tolerance` of the best.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import Field, NonNegativeFloat, PositiveInt, field_validator

from governor_core.events import ToolCalled
from governor_core.types.base import FrozenModel

__all__ = [
    "GLOBAL_STAGNATION",
    "PLATEAU_CEILING",
    "Better",
    "Progress",
    "ProgressSignal",
    "StagnationRule",
    "StagnationTracker",
    "is_plateau_at_ceiling",
]

GLOBAL_STAGNATION = "global_stagnation"
PLATEAU_CEILING = "plateau_ceiling"


class Better(StrEnum):
    """Which way a score improves."""

    HIGHER = "higher"
    LOWER = "lower"


class Progress(FrozenModel):
    """One visit's score: the best value its tool calls produced, and its direction."""

    value: float
    better: Better = Better.HIGHER

    @field_validator("value")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("a progress score must be finite")
        return value

    def beats(self, other: float) -> bool:
        return self.value < other if self.better is Better.LOWER else self.value > other


class StagnationRule(FrozenModel):
    """When the run counts as stagnant. The defaults are GOVERNOR's."""

    triggers: frozenset[str] = Field(default_factory=frozenset)
    """Exits that count as a barren trip when the score did not improve
    (GOVERNOR: ``below_threshold``). Empty turns the stagnation halt off."""
    max_trips: PositiveInt = 3
    ceiling_tolerance: NonNegativeFloat = 0.005
    ceiling_min_visits: PositiveInt = 4


@runtime_checkable
class ProgressSignal(Protocol):
    """Maps a visit's tool-call events to a score (architecture 7.8)."""

    @property
    def stagnation(self) -> StagnationRule: ...

    def score(self, events: Sequence[ToolCalled]) -> Progress | None:
        """The visit's score, or ``None`` if it produced none. Pure."""
        ...


def is_plateau_at_ceiling(
    scores: Sequence[float], best: Progress | None, rule: StagnationRule
) -> bool:
    """Did the last scored visits cluster within the tolerance of the best?

    From GOVERNOR's ``_is_plateau_at_ceiling``: only the tail counts, because
    early baselines often score low before the work improves them.
    """
    if best is None or len(scores) < rule.ceiling_min_visits:
        return False
    tail = scores[-rule.ceiling_min_visits :]
    if best.better is Better.LOWER:
        return all(s - best.value <= rule.ceiling_tolerance for s in tail)
    return all(best.value - s <= rule.ceiling_tolerance for s in tail)


class StagnationTracker:
    """The run's best score, its scored visits and its barren trips."""

    def __init__(self, rule: StagnationRule) -> None:
        self._rule = rule
        self._best: Progress | None = None
        self._scores: list[float] = []
        self._trips = 0

    @property
    def best(self) -> Progress | None:
        return self._best

    @property
    def trips(self) -> int:
        return self._trips

    def observe(self, score: Progress | None, trigger: str) -> str | None:
        """Record one visit. Returns a halt reason, or ``None`` to go on."""
        improved = False
        if score is not None:
            self._scores.append(score.value)
            if self._best is None or score.beats(self._best.value):
                self._best = score
                improved = True
        if improved:
            self._trips = 0
            return None
        if trigger in self._rule.triggers:
            self._trips += 1
            if self._trips >= self._rule.max_trips:
                return PLATEAU_CEILING if self.at_ceiling() else GLOBAL_STAGNATION
        return None

    def at_ceiling(self) -> bool:
        return is_plateau_at_ceiling(self._scores, self._best, self._rule)
