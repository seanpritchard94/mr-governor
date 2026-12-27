"""A monitoring decorator: one span per port call.

The span is named ``<port>.<method>``, except a tool call (a call whose
first argument is a :class:`~governor_core.types.tools.ToolCall`), whose span
follows the span contract (:mod:`governor_core.telemetry`): it is named by
the bare tool name, carries its target as an attribute, and records the
arguments, the result's text and whether it was an error. A failed call
marks the span failed and the error propagates unchanged. A
``ModelClient.complete`` call is also recorded with
:meth:`Span.record_model_call`, so evaluators see the request and response.
Monitors never raise into the caller, so this decorator never fails a call
that would otherwise succeed. ``attributes`` go on every span it opens, such
as the run, phase and visit a worker's tool calls belong to.
"""

from __future__ import annotations

from collections.abc import Mapping

from governor_core.decorators.base import CallNext, PortCall
from governor_core.ports.model import ModelRequest, ModelResponse
from governor_core.ports.monitor import Monitor, SpanKind
from governor_core.telemetry import record_tool_call, tool_span_attributes, tool_span_name
from governor_core.types.json import JsonValue
from governor_core.types.tools import ToolCall, ToolResult

__all__ = ["Monitoring"]


class Monitoring:
    def __init__(
        self,
        monitor: Monitor,
        kind: SpanKind,
        *,
        attributes: Mapping[str, JsonValue] | None = None,
    ) -> None:
        self._monitor = monitor
        self._kind = kind
        self._attributes = dict(attributes or {})

    async def __call__(self, call: PortCall, proceed: CallNext) -> object:
        # The port methods take one subject (a ToolCall or a ModelRequest),
        # positionally or by its parameter name.
        first = call.args[0] if call.args else call.kwargs.get("call", call.kwargs.get("request"))
        attributes: dict[str, JsonValue] = {
            **self._attributes,
            "governor.port": call.port,
            "governor.method": call.method,
        }
        if isinstance(first, ToolCall):
            name = tool_span_name(first.name)
            attributes |= tool_span_attributes(first.name)
        else:
            name = f"{call.port}.{call.method}"
        with self._monitor.span(name, self._kind, attributes=attributes) as span:
            try:
                result = await proceed()
            except BaseException as exc:
                span.record_error(exc)
                raise
            if isinstance(result, ModelResponse) and isinstance(first, ModelRequest):
                span.record_model_call(first, result)
            elif isinstance(first, ToolCall) and isinstance(result, ToolResult):
                record_tool_call(span, first, result)
            return result
