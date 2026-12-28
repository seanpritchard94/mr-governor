"""One guard chain per guard point, and the screening of many items under one budget."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from governor_core.guard_chain import ChainResult, GuardChain, GuardOutcome
from governor_core.ports.guard import Allow, Block, GuardInput, GuardPoint, Redact, Verdict

__all__ = ["Item", "ItemResult", "Screener"]

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Item:
    """One piece of content to screen at one guard point."""

    point: GuardPoint
    content: str


@dataclass(frozen=True, slots=True)
class ItemResult:
    item: Item
    verdict: Verdict
    outcomes: tuple[GuardOutcome, ...]

    @property
    def blocked(self) -> bool:
        return isinstance(self.verdict, Block)

    @property
    def redacted(self) -> str | None:
        return self.verdict.content if isinstance(self.verdict, Redact) else None


class Screener:
    """Screens items with the chain of each item's guard point.

    A point with no chain blocks every item (fail closed): a request that
    needs a guard point the service was not configured for is refused, not
    passed.
    """

    def __init__(
        self,
        chains: Mapping[GuardPoint, GuardChain],
        *,
        budget_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if budget_seconds <= 0:
            raise ValueError("a request needs a positive latency budget")
        self._chains = dict(chains)
        self._budget = budget_seconds
        self._clock = clock

    @property
    def points(self) -> frozenset[GuardPoint]:
        return frozenset(self._chains)

    def deadline(self) -> float:
        """The end of a new request's total latency budget, on the screener's clock."""
        return self._clock() + self._budget

    async def screen(
        self, items: Sequence[Item], *, sub: str | None, deadline: float
    ) -> list[ItemResult]:
        """Screen every item concurrently; results are in the items' order."""
        return list(await asyncio.gather(*(self._one(i, sub, deadline) for i in items)))

    async def _one(self, item: Item, sub: str | None, deadline: float) -> ItemResult:
        chain = self._chains.get(item.point)
        if chain is None:
            return ItemResult(item, Block(reason=f"no guard chain for {item.point.value}"), ())
        if not item.content.strip():
            return ItemResult(item, Allow(), ())
        result: ChainResult = await chain.screen(
            GuardInput(point=item.point, content=item.content, sub=sub), deadline=deadline
        )
        for outcome in result.outcomes:
            if outcome.failed or not isinstance(outcome.verdict, Allow):
                _log.info(
                    "guard %s at %s for %s: %s (%s%s%s)",
                    outcome.guard,
                    item.point.value,
                    sub,
                    outcome.verdict.kind,
                    outcome.mode.value,
                    ", acted" if outcome.acted else "",
                    ", failed" if outcome.failed else "",
                )
        return ItemResult(item, result.verdict, result.outcomes)
