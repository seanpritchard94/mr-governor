"""The ``Monitor`` port: spans and telemetry. Ported from GOVERNOR's ``monitoring/base.py``.

Contract for implementations (unchanged from GOVERNOR):

- :meth:`Monitor.span` is a context manager. An exception raised inside the
  ``with`` body propagates unchanged; the span records it on the way out.
- A monitor never raises into its caller. A broken backend loses telemetry;
  it never fails a run.
- A span opened inside another span's ``with`` body is its child.

New here: :meth:`Monitor.inject` writes the current trace context into a
carrier that travels inside a payload rather than a header, such as the
phase span context in a ``PhaseSpec`` (architecture 7.4), and
:class:`SpanKind` gains ``DECISION`` for decision-model calls (7.3) and
``GUARD`` for guard-service's screening (7.6), whose verdicts are span events
(:meth:`Span.add_event`, plan 6.4).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import AbstractContextManager, contextmanager
from enum import StrEnum
from typing import Protocol, runtime_checkable

from governor_core.fail_mode import FailMode
from governor_core.ports.model import ModelRequest, ModelResponse
from governor_core.registry import Port
from governor_core.types.json import JsonValue

__all__ = ["MONITOR_PORT", "Monitor", "NoopMonitor", "NoopSpan", "Span", "SpanKind"]


class SpanKind(StrEnum):
    """What a span represents in a run's hierarchy."""

    RUN = "run"
    PHASE = "phase"
    LLM = "llm"
    TOOL = "tool"
    DECISION = "decision"
    GUARD = "guard"


@runtime_checkable
class Span(Protocol):
    """One unit of work being observed."""

    def set_input(self, value: JsonValue) -> None: ...

    def set_output(self, value: JsonValue) -> None: ...

    def set_attributes(self, attributes: Mapping[str, JsonValue]) -> None:
        """Attach queryable attributes. Keys are ``governor.*`` names."""
        ...

    def record_model_call(self, request: ModelRequest, response: ModelResponse) -> None:
        """Record one completed model call on an ``LLM`` span."""
        ...

    def record_error(self, error: BaseException | str) -> None:
        """Mark the span failed without raising."""
        ...

    def add_event(self, name: str, attributes: Mapping[str, JsonValue]) -> None:
        """Record a point-in-time event on the span, such as one guard verdict (plan 6.4)."""
        ...


@runtime_checkable
class Monitor(Protocol):
    """A monitoring backend. Implementations are interchangeable."""

    def span(
        self,
        name: str,
        kind: SpanKind,
        *,
        attributes: Mapping[str, JsonValue] | None = None,
    ) -> AbstractContextManager[Span]: ...

    def inject(self, carrier: MutableMapping[str, str]) -> None:
        """Write the current trace context into ``carrier`` (W3C ``traceparent``)."""
        ...

    def shutdown(self) -> None:
        """Flush buffered telemetry and release resources. Idempotent."""
        ...


class NoopSpan:
    """A span that records nothing."""

    def set_input(self, value: JsonValue) -> None:
        pass

    def set_output(self, value: JsonValue) -> None:
        pass

    def set_attributes(self, attributes: Mapping[str, JsonValue]) -> None:
        pass

    def record_model_call(self, request: ModelRequest, response: ModelResponse) -> None:
        pass

    def record_error(self, error: BaseException | str) -> None:
        pass

    def add_event(self, name: str, attributes: Mapping[str, JsonValue]) -> None:
        pass


_NOOP_SPAN = NoopSpan()


class NoopMonitor:
    """The null monitor: no backend, no cost. Exceptions in a span body propagate."""

    def span(
        self,
        name: str,
        kind: SpanKind,
        *,
        attributes: Mapping[str, JsonValue] | None = None,
    ) -> AbstractContextManager[Span]:
        return _noop_span()

    def inject(self, carrier: MutableMapping[str, str]) -> None:
        pass

    def shutdown(self) -> None:
        pass


@contextmanager
def _noop_span() -> Iterator[Span]:
    yield _NOOP_SPAN


MONITOR_PORT = Port[Monitor](name="monitor", fail_mode=FailMode.OPEN, null=NoopMonitor)
"""Observability fails open: a broken backend degrades to :class:`NoopMonitor`."""
