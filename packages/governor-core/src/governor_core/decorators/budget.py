"""A budget breaker (architecture section 8).

Before each call it checks a :class:`~governor_core.budget.BudgetLedger` and
refuses with :class:`~governor_core.budget.BudgetExhaustedError` once a budget
is spent; after a successful call it charges what the call used, as the
``meter`` reports it. Share one ledger between the ``ModelClient`` and the
``ToolSession`` of a visit so the limits apply across both.

This is the worker's copy of the budget: it lets a visit stop cleanly. The
gateway's metering is the budget of record, and the engine checks it at
every token refresh.
"""

from __future__ import annotations

from collections.abc import Callable

from governor_core.budget import BudgetExhaustedError, BudgetLedger, Spend
from governor_core.decorators.base import PortCall, Proceed
from governor_core.ports.model import ModelResponse

__all__ = ["BudgetBreaker", "Meter", "model_meter", "tool_call_meter"]

type Meter = Callable[[PortCall, object], Spend]
"""What one successful call used, from the call and its result."""


def model_meter(call: PortCall, result: object) -> Spend:
    """A ``ModelClient.complete`` call is one turn and costs what the response says."""
    if isinstance(result, ModelResponse):
        return Spend(turns=1, cost_usd=result.cost.usd)
    return Spend()


def tool_call_meter(call: PortCall, result: object) -> Spend:
    """A ``ToolSession.call_tool`` call is one tool call. Listing is free."""
    return Spend(tool_calls=1) if call.method == "call_tool" else Spend()


class BudgetBreaker:
    def __init__(self, ledger: BudgetLedger, meter: Meter) -> None:
        self._ledger = ledger
        self._meter = meter

    async def __call__(self, call: PortCall, proceed: Proceed) -> object:
        dimension = self._ledger.exhausted()
        if dimension is not None:
            raise BudgetExhaustedError(dimension)
        result = await proceed()
        self._ledger.charge(self._meter(call, result))
        return result
