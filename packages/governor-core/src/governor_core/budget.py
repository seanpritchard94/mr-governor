"""Budget accounting for one phase visit or one run (architecture section 8).

The budget of record is what the gateway meters (the ``CallLog`` port). This
ledger is the worker's and engine's local copy: it lets a caller stop cleanly
*before* the gateway refuses, and it is what the budget breaker decorator
(:mod:`governor_core.decorators`) charges. It is pure: the clock is injected.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from governor_core.lifecycle.schema import Budgets

__all__ = ["BudgetDimension", "BudgetExhaustedError", "BudgetLedger", "Spend", "utc_now"]


def utc_now() -> datetime:
    """The current time, timezone-aware. The default clock; inject another in tests."""
    return datetime.now(UTC)


class BudgetDimension(StrEnum):
    """Which budget ran out."""

    TURNS = "turns"
    TOOL_CALLS = "tool_calls"
    COST = "cost"
    DEADLINE = "deadline"


class BudgetExhaustedError(Exception):
    """A budget ran out, so the call was not made. End the visit cleanly."""

    def __init__(self, dimension: BudgetDimension) -> None:
        self.dimension = dimension
        super().__init__(f"the {dimension.value} budget is spent")


class Spend(BaseModel):
    """What one call, or many, used up.

    ``tool_calls`` counts calls the model issued. Job-status polls never count
    (architecture 7.1, "Long-running jobs"): ``ToolSession`` makes them itself.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    turns: NonNegativeInt = 0
    tool_calls: NonNegativeInt = 0
    cost_usd: Decimal = Field(default=Decimal(0), ge=0, allow_inf_nan=False)

    def __add__(self, other: Spend) -> Spend:
        return Spend(
            turns=self.turns + other.turns,
            tool_calls=self.tool_calls + other.tool_calls,
            cost_usd=self.cost_usd + other.cost_usd,
        )


class BudgetLedger:
    """Limits, what has been spent against them, and a deadline.

    A dimension is exhausted once its spend reaches its limit, so the call
    that would go over is refused before it is made. ``None`` limits never
    run out. The deadline is ``deadline`` if given, else ``deadline_seconds``
    from ``limits`` counted from construction.
    """

    def __init__(
        self,
        limits: Budgets,
        *,
        deadline: datetime | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._limits = limits
        self._clock = clock
        if deadline is None and limits.deadline_seconds is not None:
            deadline = clock() + timedelta(seconds=limits.deadline_seconds)
        self._deadline = deadline
        self._spent = Spend()
        self._reserved = Spend()

    @property
    def limits(self) -> Budgets:
        return self._limits

    @property
    def deadline(self) -> datetime | None:
        return self._deadline

    @property
    def spent(self) -> Spend:
        return self._spent

    @property
    def reserved(self) -> Spend:
        """Spend held by calls in flight (see :meth:`reserve`)."""
        return self._reserved

    def charge(self, spend: Spend) -> None:
        self._spent = self._spent + spend

    def reserve(
        self, spend: Spend, *, ignore: Collection[BudgetDimension] = ()
    ) -> BudgetDimension | None:
        """Hold ``spend`` for a call about to be made, unless a budget has run out.

        Returns the exhausted dimension (and holds nothing) if the budget is
        already spent counting earlier reservations, else ``None``. Dimensions
        in ``ignore`` do not stop the call (see :meth:`exhausted`). Pair every
        successful reservation with :meth:`release`.
        """
        dimension = self.exhausted(ignore=ignore)
        if dimension is None:
            self._reserved = self._reserved + spend
        return dimension

    def release(self, spend: Spend) -> None:
        r = self._reserved
        self._reserved = Spend(
            turns=r.turns - spend.turns,
            tool_calls=r.tool_calls - spend.tool_calls,
            cost_usd=r.cost_usd - spend.cost_usd,
        )

    def exhausted(self, *, ignore: Collection[BudgetDimension] = ()) -> BudgetDimension | None:
        """The first dimension that has run out, counting reservations, or ``None``.

        Checked in a fixed order: deadline, cost, tool calls, turns. Dimensions
        in ``ignore`` are skipped: a spent tool-call budget, for example, does
        not stop a model call, so the model can still finish the visit.
        """
        limits, spent = self._limits, self._spent + self._reserved
        found: list[BudgetDimension] = []
        if self._deadline is not None and self._clock() >= self._deadline:
            found.append(BudgetDimension.DEADLINE)
        if limits.cost_usd is not None and spent.cost_usd >= Decimal(str(limits.cost_usd)):
            found.append(BudgetDimension.COST)
        if limits.tool_calls is not None and spent.tool_calls >= limits.tool_calls:
            found.append(BudgetDimension.TOOL_CALLS)
        if limits.turns is not None and spent.turns >= limits.turns:
            found.append(BudgetDimension.TURNS)
        return next((d for d in found if d not in ignore), None)
