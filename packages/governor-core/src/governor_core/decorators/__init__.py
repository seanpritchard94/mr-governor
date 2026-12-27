"""Generic decorators that wrap any port: timeout, circuit breaker, budget breaker, monitoring.

Wrap with :func:`decorate`, innermost first::

    client = decorate(client, Monitoring(monitor, SpanKind.LLM), port="model")
    client = decorate(client, BudgetBreaker(ledger, model_meter), port="model")
    client = decorate(client, CircuitBreaker(failure_threshold=5, reset_after=30), port="model")
    client = decorate(client, Timeout(120), port="model")

No retry decorator, on purpose: see :mod:`governor_core.decorators.base`.
"""

from governor_core.budget import BudgetExhaustedError
from governor_core.decorators.base import Interceptor, PortCall, Proceed, decorate
from governor_core.decorators.budget import BudgetBreaker, Meter, model_meter, tool_call_meter
from governor_core.decorators.circuit import (
    BreakerState,
    CircuitBreaker,
    CircuitOpenError,
    counts_as_failure,
)
from governor_core.decorators.monitoring import Monitoring
from governor_core.decorators.timeout import PortTimeoutError, Timeout

__all__ = [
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
    "Proceed",
    "Timeout",
    "counts_as_failure",
    "decorate",
    "model_meter",
    "tool_call_meter",
]
