"""Generic decorators that wrap any port: timeout, circuit breaker, budget breaker, monitoring.

Wrap with :func:`decorate`, innermost first::

    client = decorate(client, Monitoring(monitor, SpanKind.LLM), port="model")
    client = decorate(client, BudgetBreaker(ledger, MODEL_METER), port="model")
    client = decorate(client, CircuitBreaker(failure_threshold=5, reset_after=30), port="model")
    client = decorate(client, Timeout(120), port="model")

No retry decorator, on purpose: see :mod:`governor_core.decorators.base`.
"""

from governor_core.budget import BudgetExhaustedError
from governor_core.decorators.base import CallNext, Interceptor, PortCall, decorate
from governor_core.decorators.budget import MODEL_METER, TOOL_CALL_METER, BudgetBreaker, Meter
from governor_core.decorators.circuit import (
    BreakerState,
    CircuitBreaker,
    CircuitOpenError,
    counts_as_decision_failure,
    counts_as_failure,
)
from governor_core.decorators.monitoring import Monitoring
from governor_core.decorators.timeout import PortTimeoutError, Timeout

__all__ = [
    "MODEL_METER",
    "TOOL_CALL_METER",
    "BreakerState",
    "BudgetBreaker",
    "BudgetExhaustedError",
    "CircuitBreaker",
    "CircuitOpenError",
    "Interceptor",
    "Meter",
    "Monitoring",
    "PortCall",
    "PortTimeoutError",
    "CallNext",
    "Timeout",
    "counts_as_decision_failure",
    "counts_as_failure",
    "decorate",
]
