"""Generic decorators that wrap any port: timeout, circuit breaker, budget breaker, monitoring.

Wrap with :func:`decorate`, innermost first::

    client = decorate(client, Monitoring(monitor, SpanKind.LLM), port="model")
    client = decorate(client, Timeout(120), port="model")
    client = decorate(client, CircuitBreaker(failure_threshold=5, reset_after=30), port="model")
    client = decorate(client, BudgetBreaker(ledger, MODEL_METER), port="model")

The timeout sits inside the circuit breaker, so a call it cancels counts as a
failure (outside it, the breaker would see only a cancellation). The budget
breaker is outermost, so a call the budget refuses never reaches the breaker.
The agent worker wires them in this order (plan 3.5).

No retry decorator, on purpose: see :mod:`governor_core.decorators.base`.
:class:`DecisionFallback` is not an interceptor but a ``DecisionClient`` over
other clients (Chain of Responsibility): see
:mod:`governor_core.decorators.fallback`.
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
from governor_core.decorators.fallback import (
    FAIL_MODE_SOURCE,
    FAIL_OPEN_REASON,
    DecisionFallback,
    DecisionFallbackExhaustedError,
    FallbackLink,
    SourcedAnswers,
    falls_back,
    is_fail_open,
)
from governor_core.decorators.monitoring import Monitoring
from governor_core.decorators.timeout import PortTimeoutError, Timeout

__all__ = [
    "FAIL_MODE_SOURCE",
    "FAIL_OPEN_REASON",
    "MODEL_METER",
    "TOOL_CALL_METER",
    "BreakerState",
    "BudgetBreaker",
    "BudgetExhaustedError",
    "CircuitBreaker",
    "CircuitOpenError",
    "DecisionFallback",
    "DecisionFallbackExhaustedError",
    "FallbackLink",
    "SourcedAnswers",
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
    "falls_back",
    "is_fail_open",
]
