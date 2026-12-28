"""Domain events and the in-process event bus (architecture principle 6).

The engine and the worker publish events; audit, monitoring and memory
subscribe (Observer), so the loop never calls them directly.

**Worker events are untrusted.** An event's ``origin`` says which process
published it, but the worker writes its own events, so the audit record of
tool and model calls comes from the gateway's ``CallLog`` and worker events
are checked against it (architecture section 7.1). A worker event may steer
workflow quality (the resample rule in 7.7 reads its refusal codes); it never
proves that a call happened.

Phases are lifecycle data, so events name them with plain strings.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeInt, field_validator

from governor_core.fail_mode import FailMode
from governor_core.types.cost import Cost
from governor_core.types.json import JsonObject
from governor_core.types.tools import TOOL_NAME_PATTERN

__all__ = [
    "PREVIEW_CHARS",
    "AnyEvent",
    "DomainEvent",
    "EventBus",
    "Handler",
    "Origin",
    "PhaseFinished",
    "PhaseStarted",
    "RunFinished",
    "Subscription",
    "ToolCalled",
    "preview",
]

_log = logging.getLogger(__name__)

PREVIEW_CHARS = 300
"""How much of a tool call's arguments and result a :class:`ToolCalled` keeps."""


def preview(text: str) -> str:
    """``text`` clipped to :data:`PREVIEW_CHARS`, with ``...`` when it was cut."""
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "..."


class Origin(StrEnum):
    """Which process published an event."""

    ENGINE = "engine"
    WORKER = "worker"


class DomainEvent(BaseModel):
    """Fields every event carries. Subclasses add a literal ``kind``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1)
    origin: Origin
    occurred_at: AwareDatetime


class _VisitEvent(DomainEvent):
    phase: str = Field(min_length=1)
    visit: NonNegativeInt
    """The run's visit counter: 0 for the first phase visit, then one more per
    visit, so revisits of a phase after a backtrack stay distinct."""


class PhaseStarted(_VisitEvent):
    """The engine opened a phase visit."""

    kind: Literal["phase_started"] = "phase_started"


class ToolCalled(_VisitEvent):
    """A tool call finished during a visit.

    Carries the call's outcome and structured content (for gates and engine
    policy). ``refusal_code`` is the result's
    :data:`~governor_core.types.tools.REFUSAL_CODE_KEY`, lifted out so
    ``on_phase_end`` can match on it; it is kept for a job's result too. Its
    arguments and text appear only as short previews, for the phase span's
    tool log, which Phoenix judges read (span contract, plan 1.6); nothing
    may steer on them.
    """

    kind: Literal["tool_called"] = "tool_called"
    call_id: str = Field(min_length=1)
    tool: str = Field(pattern=TOOL_NAME_PATTERN)
    is_error: bool = False
    structured_content: JsonObject | None = None
    refusal_code: str | None = None
    reached_gateway: bool = True
    """False when the runtime refused the call itself (an unparseable name, a
    tool the directive forbids), so the gateway never saw it. The audit
    reconciles only calls that reached the gateway (plan 2.4); a worker that
    hides a real call this way leaves the gateway's record unmatched, which
    the audit flags."""
    arguments_preview: str = ""
    """The call's arguments as JSON, clipped to :data:`PREVIEW_CHARS` (model-written)."""
    result_preview: str = ""
    """The start of the result's text, clipped to :data:`PREVIEW_CHARS` (tool output)."""

    @field_validator("arguments_preview", "result_preview", mode="after")
    @classmethod
    def _clip_preview(cls, value: str) -> str:
        # Clipped here rather than rejected, so a producer cannot lose the
        # event by passing a long value.
        return preview(value)


class PhaseFinished(_VisitEvent):
    """A phase visit ended with a transition trigger."""

    kind: Literal["phase_finished"] = "phase_finished"
    trigger: str = Field(min_length=1)
    budget_exhausted: bool = False
    cost: Cost = Cost()


class RunFinished(DomainEvent):
    """A run ended. ``termination_reason`` is from the run's fixed set."""

    kind: Literal["run_finished"] = "run_finished"
    termination_reason: str = Field(min_length=1)
    cost: Cost = Cost()


type AnyEvent = Annotated[
    PhaseStarted | ToolCalled | PhaseFinished | RunFinished, Field(discriminator="kind")
]
"""Any core event, for parsing a stream of them (``TypeAdapter(AnyEvent)``)."""

type Handler[E: DomainEvent] = Callable[[E], None]


@dataclass(frozen=True, slots=True)
class _Subscriber:
    event_type: type[DomainEvent]
    handler: Callable[[DomainEvent], None]
    fail_mode: FailMode


class Subscription:
    """Handle returned by :meth:`EventBus.subscribe`; call :meth:`cancel` to stop."""

    def __init__(self, bus: EventBus, subscriber: _Subscriber) -> None:
        self._bus = bus
        self._subscriber = subscriber

    def cancel(self) -> None:
        self._bus._remove(self._subscriber)


class EventBus:
    """A synchronous, in-process publish and subscribe bus.

    ``publish`` calls every matching handler in subscription order, in the
    caller's thread, before it returns. A handler subscribed to a base class
    (such as :class:`DomainEvent`) receives every subclass. Handlers must
    be quick: one that does I/O should queue the work (for example in an
    outbox) and return.

    Each subscription has a fail mode. A fail-open handler that raises is
    logged and skipped. A fail-closed handler that raises does not stop the
    other handlers, but ``publish`` then raises an :class:`ExceptionGroup` of
    the fail-closed errors. Observability and memory subscribe fail open.
    """

    def __init__(self, *, log: logging.Logger = _log) -> None:
        self._subscribers: list[_Subscriber] = []
        self._log = log

    def subscribe[E: DomainEvent](
        self,
        event_type: type[E],
        handler: Handler[E],
        *,
        fail_mode: FailMode = FailMode.OPEN,
    ) -> Subscription:
        # The handler accepts only E; publish calls it only for instances of
        # event_type (a subclass of E), so widening the stored type is safe.
        stored: Callable[[DomainEvent], None] = handler  # type: ignore[assignment]  # see above
        subscriber = _Subscriber(event_type, stored, fail_mode)
        self._subscribers.append(subscriber)
        return Subscription(self, subscriber)

    def publish(self, event: DomainEvent) -> None:
        failures: list[Exception] = []
        for subscriber in tuple(self._subscribers):
            if not isinstance(event, subscriber.event_type):
                continue
            try:
                subscriber.handler(event)
            except Exception as exc:
                if subscriber.fail_mode is FailMode.CLOSED:
                    failures.append(exc)
                else:
                    self._log.warning(
                        "Event handler %r failed on %s; it fails open, so publishing continues.",
                        subscriber.handler,
                        type(event).__name__,
                        exc_info=exc,
                    )
        if failures:
            raise ExceptionGroup(f"Fail-closed handlers failed on {type(event).__name__}", failures)

    def _remove(self, subscriber: _Subscriber) -> None:
        # Identity, not equality: the same handler may be subscribed twice.
        self._subscribers = [s for s in self._subscribers if s is not subscriber]
