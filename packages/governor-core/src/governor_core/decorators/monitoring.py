"""A monitoring decorator: one span per port call.

The span is named ``<port>.<method>``. A failed call marks the span failed
and the error propagates unchanged. A ``ModelClient.complete`` call is also
recorded with :meth:`Span.record_model_call`, so evaluators see the request
and response. Monitors never raise into the caller, so this decorator never
fails a call that would otherwise succeed.
"""

from __future__ import annotations

from governor_core.decorators.base import CallNext, PortCall
from governor_core.ports.model import ModelRequest, ModelResponse
from governor_core.ports.monitor import Monitor, SpanKind

__all__ = ["Monitoring"]


class Monitoring:
    def __init__(self, monitor: Monitor, kind: SpanKind) -> None:
        self._monitor = monitor
        self._kind = kind

    async def __call__(self, call: PortCall, proceed: CallNext) -> object:
        attributes = {"governor.port": call.port, "governor.method": call.method}
        with self._monitor.span(
            f"{call.port}.{call.method}", self._kind, attributes=attributes
        ) as span:
            try:
                result = await proceed()
            except BaseException as exc:
                span.record_error(exc)
                raise
            request = call.args[0] if call.args else call.kwargs.get("request")
            if isinstance(result, ModelResponse) and isinstance(request, ModelRequest):
                span.record_model_call(request, result)
            return result
