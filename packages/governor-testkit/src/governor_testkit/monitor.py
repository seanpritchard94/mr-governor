"""An in-memory ``Monitor``: records spans for tests. Ported from GOVERNOR's ``InMemoryMonitor``.

It stores values exactly as given (no content policy, no serialization), so
tests can assert on the real objects. Nesting follows the call context
(a :class:`~contextvars.ContextVar`), so it survives ``await`` points and
keeps concurrent tasks apart, as an OpenTelemetry backend does.

Changes from GOVERNOR, following the port (review queue, 0.4 item 12):
``record_llm`` is :meth:`RecordedSpan.record_model_call` over the port's
own request and response types, and :meth:`InMemoryMonitor.inject` writes a
W3C ``traceparent`` for the current span, so a test can check that the
phase span context reaches a ``PhaseSpec``.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from governor_core.ports.model import ModelRequest, ModelResponse
from governor_core.ports.monitor import Span, SpanKind
from governor_core.types.json import JsonValue

__all__ = ["InMemoryMonitor", "ModelCall", "RecordedSpan"]


@dataclass(frozen=True, slots=True)
class ModelCall:
    """One model call recorded on an ``LLM`` span."""

    request: ModelRequest
    response: ModelResponse


@dataclass(eq=False)
class RecordedSpan:
    """One span captured by :class:`InMemoryMonitor`. It is also the ``Span`` the body sees."""

    name: str
    kind: SpanKind
    trace_id: str
    span_id: str
    attributes: dict[str, JsonValue] = field(default_factory=dict)
    parent: RecordedSpan | None = None
    input: JsonValue = None
    output: JsonValue = None
    model_calls: list[ModelCall] = field(default_factory=list)
    error: BaseException | str | None = None
    events: list[tuple[str, dict[str, JsonValue]]] = field(default_factory=list)
    ended: bool = False

    def set_input(self, value: JsonValue) -> None:
        self.input = value

    def set_output(self, value: JsonValue) -> None:
        self.output = value

    def set_attributes(self, attributes: Mapping[str, JsonValue]) -> None:
        self.attributes.update(attributes)

    def record_model_call(self, request: ModelRequest, response: ModelResponse) -> None:
        self.model_calls.append(ModelCall(request, response))

    def record_error(self, error: BaseException | str) -> None:
        self.error = error

    def add_event(self, name: str, attributes: Mapping[str, JsonValue]) -> None:
        self.events.append((name, dict(attributes)))

    @property
    def traceparent(self) -> str:
        """This span's context as a W3C ``traceparent`` header value."""
        return f"00-{self.trace_id}-{self.span_id}-01"


class InMemoryMonitor:
    """Collects every span in :attr:`spans`, in start order."""

    def __init__(self) -> None:
        self.spans: list[RecordedSpan] = []
        self.shut_down = False
        self._ids = itertools.count(1)
        self._current: ContextVar[RecordedSpan | None] = ContextVar(
            f"in_memory_monitor_{id(self)}", default=None
        )

    def span(
        self,
        name: str,
        kind: SpanKind,
        *,
        attributes: Mapping[str, JsonValue] | None = None,
    ) -> AbstractContextManager[Span]:
        return self._span(name, kind, dict(attributes or {}))

    @contextmanager
    def _span(
        self, name: str, kind: SpanKind, attributes: dict[str, JsonValue]
    ) -> Iterator[RecordedSpan]:
        parent = self._current.get()
        number = next(self._ids)
        recorded = RecordedSpan(
            name=name,
            kind=kind,
            # A root span starts a trace; ids are counters, so tests are deterministic.
            trace_id=parent.trace_id if parent is not None else f"{number:032x}",
            span_id=f"{number:016x}",
            attributes=attributes,
            parent=parent,
        )
        self.spans.append(recorded)
        token = self._current.set(recorded)
        try:
            yield recorded
        except BaseException as exc:
            recorded.error = exc
            raise
        finally:
            recorded.ended = True
            self._current.reset(token)

    def inject(self, carrier: MutableMapping[str, str]) -> None:
        current = self._current.get()
        if current is not None:
            carrier["traceparent"] = current.traceparent

    def shutdown(self) -> None:
        self.shut_down = True

    def by_kind(self, kind: SpanKind) -> list[RecordedSpan]:
        return [s for s in self.spans if s.kind is kind]

    def by_name(self, name: str) -> list[RecordedSpan]:
        return [s for s in self.spans if s.name == name]
