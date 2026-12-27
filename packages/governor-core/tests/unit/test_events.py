import logging
from datetime import UTC, datetime

import pytest
from pydantic import TypeAdapter, ValidationError

from governor_core.events import (
    AnyEvent,
    DomainEvent,
    EventBus,
    Origin,
    PhaseFinished,
    PhaseStarted,
    RunFinished,
    ToolCalled,
)
from governor_core.fail_mode import FailMode
from governor_core.types import Cost, Usage

NOW = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)


def started(visit: int = 0) -> PhaseStarted:
    return PhaseStarted(
        run_id="r1", origin=Origin.ENGINE, occurred_at=NOW, phase="EDA", visit=visit
    )


def tool_called() -> ToolCalled:
    return ToolCalled(
        run_id="r1",
        origin=Origin.WORKER,
        occurred_at=NOW,
        phase="Modeling",
        visit=3,
        call_id="c1",
        tool="ds-tools/stack_models",
        is_error=True,
        structured_content={"refusal": "reject_stack_if_resampled"},
    )


# ------------------------------------------------------------ the bus


def test_handlers_receive_matching_events_in_subscription_order() -> None:
    bus = EventBus()
    seen: list[str] = []
    bus.subscribe(PhaseStarted, lambda e: seen.append(f"a{e.visit}"))
    bus.subscribe(PhaseStarted, lambda e: seen.append(f"b{e.visit}"))
    bus.subscribe(RunFinished, lambda e: seen.append("run"))
    bus.publish(started(1))
    assert seen == ["a1", "b1"]


def test_base_class_subscription_receives_every_event() -> None:
    bus = EventBus()
    seen: list[DomainEvent] = []
    bus.subscribe(DomainEvent, seen.append)
    bus.publish(started())
    bus.publish(tool_called())
    assert [type(e) for e in seen] == [PhaseStarted, ToolCalled]


def test_cancel_stops_delivery() -> None:
    bus = EventBus()
    seen: list[PhaseStarted] = []
    subscription = bus.subscribe(PhaseStarted, seen.append)
    bus.publish(started(0))
    subscription.cancel()
    bus.publish(started(1))
    assert [e.visit for e in seen] == [0]


def test_cancel_removes_only_its_own_subscription() -> None:
    bus = EventBus()
    seen: list[PhaseStarted] = []
    first = bus.subscribe(PhaseStarted, seen.append)
    bus.subscribe(PhaseStarted, seen.append)
    first.cancel()
    bus.publish(started())
    assert len(seen) == 1


def test_a_fail_open_handler_error_is_logged_and_skipped(caplog: pytest.LogCaptureFixture) -> None:
    bus = EventBus()
    seen: list[PhaseStarted] = []

    def explode(event: PhaseStarted) -> None:
        raise RuntimeError("monitor down")

    bus.subscribe(PhaseStarted, explode)
    bus.subscribe(PhaseStarted, seen.append)
    with caplog.at_level(logging.WARNING):
        bus.publish(started())
    assert len(seen) == 1
    assert "fails open" in caplog.text


def test_a_fail_closed_handler_error_raises_after_every_handler_ran() -> None:
    bus = EventBus()
    seen: list[PhaseStarted] = []

    def explode(event: PhaseStarted) -> None:
        raise RuntimeError("outbox full")

    bus.subscribe(PhaseStarted, explode, fail_mode=FailMode.CLOSED)
    bus.subscribe(PhaseStarted, seen.append)
    with pytest.raises(ExceptionGroup) as info:
        bus.publish(started())
    assert len(seen) == 1
    assert info.group_contains(RuntimeError, match="outbox full")


# ------------------------------------------------------------ the events


def test_events_are_frozen() -> None:
    event = started()
    with pytest.raises(ValidationError):
        event.visit = 2  # type: ignore[misc]  # the assignment is what is under test


def test_events_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        PhaseStarted.model_validate(
            {
                "run_id": "r",
                "origin": "engine",
                "occurred_at": NOW,
                "phase": "EDA",
                "visit": 0,
                "x": 1,
            }
        )


def test_timestamps_must_carry_a_timezone() -> None:
    with pytest.raises(ValidationError):
        PhaseStarted(
            run_id="r1",
            origin=Origin.ENGINE,
            occurred_at=datetime(2026, 1, 1),
            phase="EDA",
            visit=0,
        )


def test_tool_names_are_checked() -> None:
    with pytest.raises(ValidationError):
        ToolCalled(
            run_id="r1",
            origin=Origin.WORKER,
            occurred_at=NOW,
            phase="P",
            visit=0,
            call_id="c",
            tool="a b",
        )


def test_a_stream_of_events_round_trips_through_json() -> None:
    events: list[DomainEvent] = [
        started(),
        tool_called(),
        PhaseFinished(
            run_id="r1",
            origin=Origin.ENGINE,
            occurred_at=NOW,
            phase="Modeling",
            visit=3,
            trigger="below_threshold",
            budget_exhausted=True,
            cost=Cost(usage=Usage(input_tokens=10)),
        ),
        RunFinished(
            run_id="r1",
            origin=Origin.ENGINE,
            occurred_at=NOW,
            termination_reason="terminal_success",
        ),
    ]
    adapter: TypeAdapter[AnyEvent] = TypeAdapter(AnyEvent)
    parsed = [adapter.validate_json(e.model_dump_json()) for e in events]
    assert parsed == events
