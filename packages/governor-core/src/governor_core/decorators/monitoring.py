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

A ``DecisionClient.decide`` call records the questions (as
:attr:`~governor_core.telemetry.DecisionAttr.QUESTIONS`, and with the input
text as the span's input) and the answers as its output. While a call runs,
its span is the *call span*: the adapter underneath may add what only it
knows, such as the provider's request id or the model that answered, with
:func:`annotate_call_span`. That keeps adapters free of any monitor, which
their loaders cannot be given, and is a no-op when nothing monitors the call.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar

from governor_core.decorators.base import CallNext, PortCall
from governor_core.ports.decisions import DecisionInput, Question
from governor_core.ports.model import ModelRequest, ModelResponse
from governor_core.ports.monitor import Monitor, Span, SpanKind
from governor_core.telemetry import (
    DecisionAttr,
    record_tool_call,
    tool_span_attributes,
    tool_span_name,
)
from governor_core.types.base import FrozenModel
from governor_core.types.json import JsonValue
from governor_core.types.tools import ToolCall, ToolResult

__all__ = ["Monitoring", "annotate_call_span"]

_CALL_SPAN: ContextVar[Span | None] = ContextVar("governor_call_span", default=None)


def annotate_call_span(attributes: Mapping[str, JsonValue]) -> None:
    """Add ``attributes`` to the span of the monitored port call in progress, if any."""
    span = _CALL_SPAN.get()
    if span is not None:
        span.set_attributes(attributes)


def _questions(call: PortCall) -> tuple[Question, ...]:
    questions = call.args[1] if len(call.args) > 1 else call.kwargs.get("questions", ())
    if isinstance(questions, tuple):
        return tuple(q for q in questions if isinstance(q, Question))
    return ()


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
        first = (
            call.args[0]
            if call.args
            else call.kwargs.get("call", call.kwargs.get("request", call.kwargs.get("input")))
        )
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
        questions = _questions(call) if isinstance(first, DecisionInput) else ()
        if isinstance(first, DecisionInput):
            attributes[DecisionAttr.QUESTIONS] = [f"{q.name}@v{q.version}" for q in questions]
        with self._monitor.span(name, self._kind, attributes=attributes) as span:
            if isinstance(first, DecisionInput):
                span.set_input({"text": first.text})
            token = _CALL_SPAN.set(span)
            try:
                result = await proceed()
            except BaseException as exc:
                span.record_error(exc)
                raise
            finally:
                _CALL_SPAN.reset(token)
            if isinstance(result, ModelResponse) and isinstance(first, ModelRequest):
                span.record_model_call(first, result)
            elif isinstance(first, ToolCall) and isinstance(result, ToolResult):
                record_tool_call(span, first, result)
            elif isinstance(first, DecisionInput) and isinstance(result, tuple):
                span.set_output(
                    {"answers": [_answer_json(a) for a in result if isinstance(a, FrozenModel)]}
                )
            return result


def _answer_json(answer: FrozenModel) -> JsonValue:
    dumped: JsonValue = answer.model_dump(mode="json")
    return dumped
