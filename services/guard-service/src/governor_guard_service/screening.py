"""One guard chain per guard point, and the screening of many items under one budget.

Every :meth:`Screener.screen` runs under one ``GUARD`` span, named for the
hook that asked (``guard.webhook.request`` and so on), with the run, the
token subject and the counts as attributes and one ``guard.verdict`` event per
link and item (plan 6.4): shadow verdicts show in Phoenix this way, and the
false-positive measurement reads them. The log keeps a line for every
non-allow verdict too.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from governor_core.guard_chain import (
    GUARD_VERDICT_EVENT,
    ChainResult,
    GuardAttr,
    GuardChain,
    GuardOutcome,
    verdict_event,
)
from governor_core.ports.guard import Allow, Block, GuardInput, GuardPoint, Redact, Verdict
from governor_core.ports.monitor import Monitor, NoopMonitor, Span, SpanKind
from governor_core.telemetry import RUN_ID
from governor_core.types.json import JsonValue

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
        monitor: Monitor | None = None,
    ) -> None:
        if budget_seconds <= 0:
            raise ValueError("a request needs a positive latency budget")
        self._chains = dict(chains)
        self._budget = budget_seconds
        self._clock = clock
        self._monitor = monitor if monitor is not None else NoopMonitor()

    @property
    def points(self) -> frozenset[GuardPoint]:
        return frozenset(self._chains)

    def deadline(self) -> float:
        """The end of a new request's total latency budget, on the screener's clock."""
        return self._clock() + self._budget

    async def screen(
        self, items: Sequence[Item], *, sub: str | None, deadline: float, hook: str = "screen"
    ) -> list[ItemResult]:
        """Screen every item concurrently; results are in the items' order.

        ``hook`` names the span: which of the gateway's hooks asked.
        """
        attributes: dict[str, JsonValue] = {
            GuardAttr.HOOK: hook,
            GuardAttr.SUB: sub,
            GuardAttr.ITEMS: len(items),
        }
        run_id = _run_of(sub)
        if run_id is not None:
            attributes[RUN_ID] = run_id
        with self._monitor.span(f"guard.{hook}", SpanKind.GUARD, attributes=attributes) as span:
            results = list(await asyncio.gather(*(self._one(i, sub, deadline) for i in items)))
            _record(span, results)
        return results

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


def _run_of(sub: str | None) -> str | None:
    """The run a token subject belongs to (``<run_id>/<who>``), when it names one."""
    if sub is None:
        return None
    run_id, slash, _ = sub.rpartition("/")
    return run_id if slash and run_id else None


def _record(span: Span, results: Sequence[ItemResult]) -> None:
    """One ``guard.verdict`` event per link outcome, and the request's counts."""
    for result in results:
        if not result.outcomes and result.blocked:
            # No chain for the point: a fail-closed block no link gave.
            span.add_event(
                GUARD_VERDICT_EVENT,
                {
                    GuardAttr.POINT: result.item.point.value,
                    GuardAttr.GUARD: "(none)",
                    GuardAttr.VERDICT: result.verdict.kind,
                    GuardAttr.REASON: getattr(result.verdict, "reason", None),
                    GuardAttr.ACTED: True,
                    GuardAttr.CHARS: len(result.item.content),
                },
            )
        for outcome in result.outcomes:
            span.add_event(
                GUARD_VERDICT_EVENT, verdict_event(result.item.point, result.item.content, outcome)
            )
    span.set_attributes(
        {
            GuardAttr.BLOCKED: sum(r.blocked for r in results),
            GuardAttr.REDACTED: sum(r.redacted is not None for r in results),
        }
    )
