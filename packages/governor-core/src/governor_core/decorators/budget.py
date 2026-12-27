"""A budget breaker (architecture section 8).

Before each call it checks a :class:`~governor_core.budget.BudgetLedger` and
refuses with :class:`~governor_core.budget.BudgetExhaustedError` once a budget
is spent. Calls in flight count against the limit too: each call *reserves*
the spend known up front (one turn, one tool call) before it proceeds, so
parallel tool calls cannot all pass the same check. After a successful call
the reservation is replaced by what the call actually used; after a failed
one it is released. Share one ledger between the ``ModelClient`` and the
``ToolSession`` of a visit so the limits apply across both.

This is the worker's copy of the budget: it lets a visit stop cleanly. The
gateway's metering is the budget of record, and the engine checks it at
every token refresh.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from governor_core.budget import BudgetExhaustedError, BudgetLedger, Spend
from governor_core.decorators.base import CallNext, PortCall
from governor_core.ports.model import ModelResponse

__all__ = ["MODEL_METER", "TOOL_CALL_METER", "BudgetBreaker", "Meter"]


@dataclass(frozen=True, slots=True)
class Meter:
    """How one call spends a budget.

    ``reserve`` is what is known before the call (it must not exceed what the
    call will be charged); ``charge`` is what a successful call used, from
    its result.
    """

    reserve: Callable[[PortCall], Spend]
    charge: Callable[[PortCall, object], Spend]


def _model_charge(call: PortCall, result: object) -> Spend:
    if isinstance(result, ModelResponse):
        return Spend(turns=1, cost_usd=result.cost.usd)
    return Spend()


def _tool_spend(call: PortCall) -> Spend:
    return Spend(tool_calls=1) if call.method == "call_tool" else Spend()


MODEL_METER = Meter(
    reserve=lambda call: Spend(turns=1) if call.method == "complete" else Spend(),
    charge=_model_charge,
)
"""``ModelClient.complete`` is one turn and costs what the response says."""

TOOL_CALL_METER = Meter(reserve=_tool_spend, charge=lambda call, result: _tool_spend(call))
"""``ToolSession.call_tool`` is one tool call. Listing is free."""


class BudgetBreaker:
    def __init__(self, ledger: BudgetLedger, meter: Meter) -> None:
        self._ledger = ledger
        self._meter = meter

    async def __call__(self, call: PortCall, proceed: CallNext) -> object:
        reservation = self._meter.reserve(call)
        dimension = self._ledger.reserve(reservation)
        if dimension is not None:
            raise BudgetExhaustedError(dimension)
        try:
            result = await proceed()
        except BaseException:
            self._ledger.release(reservation)
            raise
        self._ledger.release(reservation)
        self._ledger.charge(self._meter.charge(call, result))
        return result
