"""A budget breaker (architecture section 8).

Before each call it checks a :class:`~governor_core.budget.BudgetLedger` and
refuses with :class:`~governor_core.budget.BudgetExhaustedError` once a budget
is spent. Calls in flight count against the limit too: each call *reserves*
the spend known up front (one turn, one tool call) before it proceeds, so
parallel tool calls cannot all pass the same check. After a successful call
the reservation is replaced by what the call actually used; after a failed
one it is released. Share one ledger between the ``ModelClient`` and the
``ToolSession`` of a visit so the limits apply across both.

A model call's cost is known only from its response, so it cannot be
reserved. Under a cost limit, calls whose meter says so
(``Meter.cost_known_up_front`` false, as for :data:`MODEL_METER`) therefore
run one at a time per ledger: each waits for the one before it to be
charged, then checks the budget. A visit can then overshoot its cost budget
by at most one call in all, not by one call per parallel caller. Without a
cost limit they run in parallel.

This is the worker's copy of the budget: it lets a visit stop cleanly. The
gateway's metering is the budget of record, and the engine checks it at
every token refresh.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

from governor_core.budget import BudgetDimension, BudgetExhaustedError, BudgetLedger, Spend
from governor_core.decorators.base import CallNext, PortCall
from governor_core.ports.model import ModelResponse

__all__ = ["MODEL_METER", "TOOL_CALL_METER", "BudgetBreaker", "Meter"]


@dataclass(frozen=True, slots=True)
class Meter:
    """How one call spends a budget.

    ``reserve`` is what is known before the call (it must not exceed what the
    call will be charged); ``charge`` is what a successful call used, from
    its result. ``ignores`` are budget dimensions that do not stop this kind
    of call. ``cost_known_up_front`` is false when ``reserve`` cannot include
    the call's cost, so calls under a cost limit must run one at a time.
    """

    reserve: Callable[[PortCall], Spend]
    charge: Callable[[PortCall, object], Spend]
    ignores: frozenset[BudgetDimension] = field(default_factory=frozenset)
    cost_known_up_front: bool = True


def _model_charge(call: PortCall, result: object) -> Spend:
    if isinstance(result, ModelResponse):
        return Spend(turns=1, cost_usd=result.cost.usd)
    return Spend()


def _tool_spend(call: PortCall) -> Spend:
    return Spend(tool_calls=1) if call.method == "call_tool" else Spend()


MODEL_METER = Meter(
    reserve=lambda call: Spend(turns=1) if call.method == "complete" else Spend(),
    charge=_model_charge,
    ignores=frozenset({BudgetDimension.TOOL_CALLS}),
    cost_known_up_front=False,
)
"""``ModelClient.complete`` is one turn and costs what the response says.

A spent tool-call budget does not stop it, so the model can still finish the
visit (the reference runtime's rule, review queue 1.5 item 3)."""

TOOL_CALL_METER = Meter(reserve=_tool_spend, charge=lambda call, result: _tool_spend(call))
"""``ToolSession.call_tool`` is one tool call. Listing is free."""

_SERIAL: WeakKeyDictionary[BudgetLedger, asyncio.Lock] = WeakKeyDictionary()
"""One lock per ledger, shared by every breaker on it, for calls of unknown cost."""


def _serial(ledger: BudgetLedger) -> asyncio.Lock:
    lock = _SERIAL.get(ledger)
    if lock is None:
        lock = _SERIAL[ledger] = asyncio.Lock()
    return lock


class BudgetBreaker:
    def __init__(self, ledger: BudgetLedger, meter: Meter) -> None:
        self._ledger = ledger
        self._meter = meter

    async def __call__(self, call: PortCall, proceed: CallNext) -> object:
        reservation = self._meter.reserve(call)
        serial = (
            not self._meter.cost_known_up_front
            and self._ledger.limits.cost_usd is not None
            and reservation != Spend()
        )
        guard: AbstractAsyncContextManager[object] = (
            _serial(self._ledger) if serial else nullcontext()
        )
        async with guard:
            return await self._metered(call, proceed, reservation)

    async def _metered(self, call: PortCall, proceed: CallNext, reservation: Spend) -> object:
        dimension = self._ledger.reserve(reservation, ignore=self._meter.ignores)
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
