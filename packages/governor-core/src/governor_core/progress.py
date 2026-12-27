"""The ``ProgressSignal``: a domain's fitness measure over a visit's tool results (architecture 7.8).

The engine's stagnation and plateau detection compares visits by score. The
core knows no metric, so a domain pack supplies a :class:`ProgressSignal`
that reads a visit's tool-call events and returns its best :class:`Progress`
(a score and which way is better), or ``None`` when the visit measured
nothing. ``VisitRecord.score`` carries the value.

The events come from the worker, so a score steers workflow quality only; it
proves nothing (principle 1).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import Field

from governor_core.events import ToolCalled
from governor_core.types.base import FrozenModel

__all__ = ["Progress", "ProgressSignal", "improves"]


class Progress(FrozenModel):
    """A visit's best score on the domain's fitness measure."""

    metric: str = Field(min_length=1)
    score: float
    higher_is_better: bool


def improves(candidate: float, incumbent: float, *, higher_is_better: bool) -> bool:
    """Whether ``candidate`` is strictly better than ``incumbent``."""
    return candidate > incumbent if higher_is_better else candidate < incumbent


@runtime_checkable
class ProgressSignal(Protocol):
    def measure(self, events: Sequence[ToolCalled]) -> Progress | None:
        """The best score the visit's tool results report, or ``None``."""
        ...
