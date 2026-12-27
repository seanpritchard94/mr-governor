"""An in-memory event sink: subscribes to an :class:`~governor_core.events.EventBus`
and keeps every event it sees, in order."""

from __future__ import annotations

from governor_core.events import DomainEvent, EventBus, Subscription
from governor_core.fail_mode import FailMode

__all__ = ["EventSink"]


class EventSink:
    """Records the events published on a bus.

    It subscribes fail closed, so a sink that cannot record (it never
    should) fails the publish rather than silently missing an event that a
    test then asserts is absent.
    """

    def __init__(self) -> None:
        self.events: list[DomainEvent] = []
        self._subscriptions: list[Subscription] = []

    @classmethod
    def attached(cls, bus: EventBus) -> EventSink:
        """A new sink, subscribed to every event on ``bus``."""
        sink = cls()
        sink.attach(bus)
        return sink

    def attach(self, bus: EventBus) -> None:
        self._subscriptions.append(
            bus.subscribe(DomainEvent, self.events.append, fail_mode=FailMode.CLOSED)
        )

    def detach(self) -> None:
        for subscription in self._subscriptions:
            subscription.cancel()
        self._subscriptions.clear()

    def of_type[E: DomainEvent](self, event_type: type[E]) -> list[E]:
        """The recorded events of ``event_type`` (or a subclass), in order."""
        return [e for e in self.events if isinstance(e, event_type)]

    def kinds(self) -> list[str]:
        """Each recorded event's ``kind``, in order, for compact assertions."""
        return [str(getattr(e, "kind", type(e).__name__)) for e in self.events]

    def clear(self) -> None:
        self.events.clear()
