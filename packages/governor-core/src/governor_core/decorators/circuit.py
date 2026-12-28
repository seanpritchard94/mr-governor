"""A circuit breaker (architecture section 8).

After ``failure_threshold`` consecutive failures the breaker opens and
refuses calls with :class:`CircuitOpenError`, so the caller's fallback
applies at once instead of waiting on a dead dependency. After
``reset_after`` seconds it lets one trial call through (half open): success
closes it, failure opens it again.

Refusals the dependency made on purpose are not failures: a tool denial, a
refused model request, an exhausted budget or an open inner breaker says
nothing about its health.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import StrEnum

from governor_core.budget import BudgetExhaustedError
from governor_core.decorators.base import CallNext, PortCall
from governor_core.ports.decisions import DecisionRequestError
from governor_core.ports.model import ModelRequestRefused
from governor_core.ports.tools import ToolAuthorizationError

__all__ = [
    "BreakerState",
    "CircuitBreaker",
    "CircuitOpenError",
    "counts_as_decision_failure",
    "counts_as_failure",
]


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(Exception):
    """The breaker is open: the call was not made. Apply the port's fallback."""

    def __init__(self, call: PortCall) -> None:
        self.call = call
        super().__init__(f"{call.port} circuit is open; {call.method} was not called")


def counts_as_failure(error: BaseException) -> bool:
    """The default failure test: any exception but a deliberate refusal."""
    deliberate = (
        ToolAuthorizationError,
        ModelRequestRefused,
        BudgetExhaustedError,
        CircuitOpenError,
    )
    return isinstance(error, Exception) and not isinstance(error, deliberate)


def counts_as_decision_failure(error: BaseException) -> bool:
    """The failure test for a ``DecisionClient``'s breaker (decision record 0004).

    The default test, less :class:`~governor_core.ports.decisions.DecisionRequestError`:
    a malformed request or an unknown model is a bug in the caller or its
    configuration, not a sign that the decision model is down.
    """
    return counts_as_failure(error) and not isinstance(error, DecisionRequestError)


class CircuitBreaker:
    """One breaker per dependency. Share an instance to share its state."""

    def __init__(
        self,
        *,
        failure_threshold: int,
        reset_after: float,
        clock: Callable[[], float] = time.monotonic,
        is_failure: Callable[[BaseException], bool] = counts_as_failure,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if reset_after <= 0:
            raise ValueError("reset_after must be positive")
        self._threshold = failure_threshold
        self._reset_after = reset_after
        self._clock = clock
        self._is_failure = is_failure
        self._failures = 0
        self._opened_at: float | None = None
        self._trial_running = False

    @property
    def state(self) -> BreakerState:
        if self._opened_at is None:
            return BreakerState.CLOSED
        if self._clock() - self._opened_at >= self._reset_after:
            return BreakerState.HALF_OPEN
        return BreakerState.OPEN

    async def __call__(self, call: PortCall, proceed: CallNext) -> object:
        state = self.state
        if state is BreakerState.OPEN or (state is BreakerState.HALF_OPEN and self._trial_running):
            raise CircuitOpenError(call)
        trial = state is BreakerState.HALF_OPEN
        self._trial_running = trial
        try:
            result = await proceed()
        except BaseException as exc:
            if self._is_failure(exc):
                self._record_failure(trial)
            elif trial:
                self._trial_running = False  # inconclusive: let another trial through
            raise
        self._record_success()
        return result

    def _record_failure(self, trial: bool) -> None:
        self._trial_running = False
        self._failures += 1
        if trial or self._failures >= self._threshold:
            self._opened_at = self._clock()

    def _record_success(self) -> None:
        self._trial_running = False
        self._failures = 0
        self._opened_at = None
