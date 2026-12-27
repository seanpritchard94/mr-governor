"""The backtrack cap (from GOVERNOR's ``LoopGuard.record_backtrack``).

The engine counts how often the run takes each backtrack edge (from, to)
and halts once one edge is taken more often than the lifecycle's
``max_backtracks``. ``LoopGuard``'s tool-call counter is not ported: the
budget breaker over ``PhaseSpec``'s budgets replaces it (plan 1.5).
"""

from __future__ import annotations

__all__ = ["BacktrackCap", "BacktrackLimitError"]


class BacktrackLimitError(Exception):
    """One backtrack edge was taken more often than the cap allows."""

    def __init__(self, from_phase: str, to_phase: str, count: int, limit: int) -> None:
        self.from_phase = from_phase
        self.to_phase = to_phase
        self.count = count
        self.limit = limit
        super().__init__(
            f"Backtrack {from_phase!r} -> {to_phase!r} exceeded limit ({count}/{limit})"
        )


class BacktrackCap:
    """Counts backtracks per (from, to) edge. One instance per run."""

    def __init__(self, max_backtracks: int) -> None:
        if max_backtracks < 1:
            raise ValueError("max_backtracks must be at least 1")
        self._limit = max_backtracks
        self._counts: dict[tuple[str, str], int] = {}

    @property
    def limit(self) -> int:
        return self._limit

    def count(self, from_phase: str, to_phase: str) -> int:
        return self._counts.get((from_phase, to_phase), 0)

    def record(self, from_phase: str, to_phase: str) -> None:
        """Count one backtrack. Raises :class:`BacktrackLimitError` past the cap."""
        key = (from_phase, to_phase)
        self._counts[key] = self._counts.get(key, 0) + 1
        if self._counts[key] > self._limit:
            raise BacktrackLimitError(from_phase, to_phase, self._counts[key], self._limit)
