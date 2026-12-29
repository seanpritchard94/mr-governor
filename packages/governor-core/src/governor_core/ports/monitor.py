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

Plan 3.4 adds :meth:`Monitor.attach`, the receiving end of ``inject``: spans
opened inside its ``with`` body are children of the carrier's context, so a
worker's spans nest under the engine's phase span (decision record 0039).
A monitor that can trace HTTP servers also satisfies :class:`AsgiTracing`,
which a composition root uses to wrap its ASGI app; HTTP clients are traced
by the adapter itself, so callers need nothing for them.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator, Mapping, MutableMapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from enum import StrEnum
from typing import Protocol, runtime_checkable

from governor_core.fail_mode import FailMode
from governor_core.ports.model import ModelRequest, ModelResponse
from governor_core.registry import Port
from governor_core.types.json import JsonValue

__all__ = [
    "MONITOR_PORT",
    "AsgiApp",
    "AsgiTracing",
    "Monitor",
    "NoopMonitor",
    "NoopSpan",
    "Span",
    "SpanKind",
    "traced_asgi",
]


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

    def attach(self, carrier: Mapping[str, str]) -> AbstractContextManager[None]:
        """Continue the trace in ``carrier`` (written by :meth:`inject`) for the ``with`` body.

        Spans opened inside the body, and HTTP calls the adapter traces, are
        children of the carrier's span, even in another process. An empty or
        malformed carrier attaches nothing: spans start their own trace, as
        they would without it. The context is the caller's task's own, so
        concurrent visits never share one. Never raises.
        """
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

    def attach(self, carrier: Mapping[str, str]) -> AbstractContextManager[None]:
        return nullcontext()

    def shutdown(self) -> None:
        pass


@contextmanager
def _noop_span() -> Iterator[Span]:
    yield _NOOP_SPAN


type AsgiApp = Callable[..., Awaitable[None]]
"""An ASGI application, ``app(scope, receive, send)``, typed loosely so the core names no server."""


@runtime_checkable
class AsgiTracing(Protocol):
    """A monitor that can trace an ASGI server's requests (architecture 7.4).

    ``trace_asgi`` returns ``app`` wrapped so each request continues the
    caller's W3C ``traceparent`` header in a server span. A composition root
    wraps its app when its monitor satisfies this protocol; the null monitor
    does not, so the app is served unwrapped.
    """

    def trace_asgi(self, app: AsgiApp) -> AsgiApp: ...


def traced_asgi(monitor: Monitor, app: AsgiApp) -> AsgiApp:
    """``app`` wrapped by ``monitor`` when it can trace ASGI servers, else ``app`` itself."""
    return monitor.trace_asgi(app) if isinstance(monitor, AsgiTracing) else app


MONITOR_PORT = Port[Monitor](name="monitor", fail_mode=FailMode.OPEN, null=NoopMonitor)
"""Observability fails open: a broken backend degrades to :class:`NoopMonitor`."""
