"""The audit log: the gateway's record of tool calls, and the worker's events checked against it (plan 2.4)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

from governor_core.events import (
    DomainEvent,
    EventBus,
    Origin,
    PhaseStarted,
    RunFinished,
    ToolCalled,
)
from governor_core.policy.names import QualifiedTool
from governor_core.ports.call_log import CallKind, CallRecord, CallStatus, InMemoryCallLog
from governor_core.ports.run_store import InMemoryRunStore, StoredRef, StoreTree
from governor_engine.records import AUDIT_ENTRY, AuditRecorder, reconcile

RUN = "run-a"
T0 = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)


def _started(visit: int) -> PhaseStarted:
    return PhaseStarted(run_id=RUN, origin=Origin.ENGINE, occurred_at=T0, phase="p", visit=visit)


def _called(
    visit: int,
    tool: str,
    call_id: str,
    *,
    is_error: bool = False,
    reached: bool = True,
    origin: Origin = Origin.WORKER,
) -> ToolCalled:
    return ToolCalled(
        run_id=RUN,
        origin=origin,
        occurred_at=T0,
        phase="p",
        visit=visit,
        call_id=call_id,
        tool=tool,
        is_error=is_error,
        reached_gateway=reached,
    )


def _record(
    sub: str,
    tool: str | None,
    seconds: int,
    *,
    status: CallStatus = CallStatus.OK,
    job: bool = False,
) -> CallRecord:
    return CallRecord(
        sub=sub,
        jti=f"{sub}-jti",
        kind=CallKind.TOOL,
        status=status,
        occurred_at=T0 + timedelta(seconds=seconds),
        tool=QualifiedTool.parse(tool) if tool is not None else None,
        job_status=job,
    )


P0, P1, ENGINE = f"{RUN}/phase-0", f"{RUN}/phase-1", f"{RUN}/engine"


def test_matching_events_and_records_reconcile_cleanly() -> None:
    events: list[DomainEvent] = [
        _started(0),
        _called(0, "t/a", "c1"),
        _called(0, "t/a", "c2"),
        _called(0, "t/b", "c3", is_error=True),
    ]
    records = {
        P0: (
            _record(P0, "t/a", 1),
            _record(P0, "t/a", 2),
            _record(P0, "t/b", 3, status=CallStatus.DENIED),
        )
    }
    result = reconcile(RUN, events, records)
    assert not result.omitted and not result.invented
    assert result.matched == {1: True, 2: True, 3: True}
    assert (result.gateway_calls, result.worker_calls) == (3, 3)


def test_a_call_the_worker_did_not_report_is_omitted() -> None:
    events: list[DomainEvent] = [_started(0), _called(0, "t/a", "c1")]
    records = {P0: (_record(P0, "t/a", 1), _record(P0, "t/secret", 2))}
    result = reconcile(RUN, events, records)
    assert [(m["problem"], m["tool"], m["sub"]) for m in result.omitted] == [
        ("omitted", "t/secret", P0)
    ]
    assert not result.invented


def test_a_call_the_gateway_never_saw_is_invented() -> None:
    events: list[DomainEvent] = [_started(0), _called(0, "t/a", "c1"), _called(0, "t/b", "c2")]
    records = {P0: (_record(P0, "t/a", 1),)}
    result = reconcile(RUN, events, records)
    assert [(m["problem"], m["tool"], m["call_id"]) for m in result.invented] == [
        ("invented", "t/b", "c2")
    ]
    assert result.matched == {1: True, 2: False}


def test_a_call_in_one_visit_does_not_back_a_report_in_another() -> None:
    events: list[DomainEvent] = [_started(0), _started(1), _called(1, "t/a", "c1")]
    records = {P0: (_record(P0, "t/a", 1),), P1: ()}
    result = reconcile(RUN, events, records)
    assert [m["problem"] for m in result.omitted] == ["omitted"]
    assert [m["visit"] for m in result.invented] == [1]


def test_job_status_polls_are_counted_not_reconciled() -> None:
    events: list[DomainEvent] = [_started(0), _called(0, "t/fit", "c1")]
    records = {
        P0: (
            _record(P0, "t/fit", 1),
            _record(P0, "t/get_job_status", 2, job=True),
            _record(P0, "t/get_job_status", 3, job=True),
        )
    }
    result = reconcile(RUN, events, records)
    assert not result.omitted and not result.invented
    assert (result.gateway_calls, result.job_status_calls) == (1, 2)


def test_a_call_refused_in_the_worker_is_not_looked_for() -> None:
    events: list[DomainEvent] = [_started(0), _called(0, "t/forbidden", "c1", reached=False)]
    result = reconcile(RUN, events, {P0: ()})
    assert not result.invented and result.local_refusals == 1
    assert 1 not in result.matched


def test_a_limit_refusal_backs_one_error_report() -> None:
    events: list[DomainEvent] = [
        _started(0),
        _called(0, "t/a", "c1", is_error=True),
        _called(0, "t/a", "c2", is_error=True),
    ]
    records = {P0: (_record(P0, None, 1, status=CallStatus.LIMITED),)}
    result = reconcile(RUN, events, records)
    assert result.limit_refusals == 1
    assert [m["call_id"] for m in result.invented] == ["c2"]


def test_a_limit_refusal_nobody_reported_is_omitted() -> None:
    records = {P0: (_record(P0, None, 1, status=CallStatus.LIMITED),)}
    result = reconcile(RUN, [_started(0)], records)
    assert [(m["problem"], m["tool"]) for m in result.omitted] == [("omitted", None)]


def test_an_unrouted_call_backs_one_error_report() -> None:
    """A model named a target that does not exist (seen live, plan 2.6): the
    gateway logged the call without a tool, and the worker reported it failed."""
    events: list[DomainEvent] = [
        _started(0),
        _called(0, "target/eval_report", "c1", is_error=True),
        _called(0, "target/fit", "c2", is_error=False),
    ]
    records = {P0: (_record(P0, None, 1, status=CallStatus.UNROUTED),)}
    result = reconcile(RUN, events, records)
    assert result.unrouted_calls == 1 and result.gateway_calls == 0
    assert [m["call_id"] for m in result.invented] == ["c2"]


def test_an_unrouted_call_nobody_reported_is_omitted() -> None:
    records = {P0: (_record(P0, None, 1, status=CallStatus.UNROUTED),)}
    result = reconcile(RUN, [_started(0)], records)
    assert [(m["problem"], m["tool"]) for m in result.omitted] == [("omitted", None)]


def test_engine_calls_are_recorded_and_not_reconciled() -> None:
    records = {ENGINE: (_record(ENGINE, "t/open_visit", 1),)}
    result = reconcile(RUN, [_started(0)], records)
    assert not result.omitted and result.gateway_calls == 1


def _audit(store: InMemoryRunStore) -> list[dict[str, object]]:
    data = asyncio.run(store.read(StoredRef(run_id=RUN, tree=StoreTree.RECORDS, name=AUDIT_ENTRY)))
    return [json.loads(line) for line in data.decode().splitlines()]


def _finished() -> RunFinished:
    return RunFinished(
        run_id=RUN, origin=Origin.ENGINE, occurred_at=T0, termination_reason="success"
    )


def test_the_audit_log_holds_the_gateways_record_and_the_reconciliation() -> None:
    store, log, bus = InMemoryRunStore(), InMemoryCallLog(), EventBus()
    recorder = AuditRecorder(store, log, settle=timedelta(0))
    recorder.attach(bus)
    log.append(_record(ENGINE, "t/open_visit", 0))
    log.append(_record(P0, "t/a", 1))
    log.append(_record(P0, "t/secret", 2))
    for event in (_started(0), _called(0, "t/a", "c1"), _finished()):
        bus.publish(event)
    asyncio.run(recorder.flush(RUN))
    entries = _audit(store)
    kinds = [e["kind"] for e in entries]
    assert kinds == [
        "phase_started",
        "tool_called",
        "run_finished",
        "gateway_call",
        "gateway_call",
        "gateway_call",
        "audit_mismatch",
        "audit_reconciliation",
    ]
    worker = entries[1]
    assert (worker["verified"], worker["gateway_match"]) == (False, True)
    gateway = [e for e in entries if e["kind"] == "gateway_call"]
    assert all(e["verified"] is True and e["source"] == "gateway" for e in gateway)
    assert [e["sub"] for e in gateway] == [ENGINE, P0, P0]
    assert gateway[0]["call_kind"] == "tool"
    summary = entries[-1]
    assert (summary["omitted"], summary["invented"], summary["settled"]) == (1, 0, True)


def test_a_flush_waits_for_the_gateways_last_export() -> None:
    store, log, bus = InMemoryRunStore(), InMemoryCallLog(), EventBus()
    clock = [0.0]
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds
        if len(sleeps) == 2:
            log.append(_record(P0, "t/a", 1))  # the export arrives on the second wait

    recorder = AuditRecorder(
        store, log, settle=timedelta(seconds=10), sleep=sleep, monotonic=lambda: clock[0]
    )
    recorder.attach(bus)
    for event in (_started(0), _called(0, "t/a", "c1"), _finished()):
        bus.publish(event)
    asyncio.run(recorder.flush(RUN))
    assert len(sleeps) == 2
    summary = _audit(store)[-1]
    assert (summary["invented"], summary["settled"]) == (0, True)


def test_a_flush_gives_up_after_settle_and_records_the_invented_call() -> None:
    store, log, bus = InMemoryRunStore(), InMemoryCallLog(), EventBus()
    clock = [0.0]

    async def sleep(seconds: float) -> None:
        clock[0] += seconds

    recorder = AuditRecorder(
        store, log, settle=timedelta(seconds=2), sleep=sleep, monotonic=lambda: clock[0]
    )
    recorder.attach(bus)
    for event in (_started(0), _called(0, "t/a", "c1"), _finished()):
        bus.publish(event)
    asyncio.run(recorder.flush(RUN))
    entries = _audit(store)
    assert [e["problem"] for e in entries if e["kind"] == "audit_mismatch"] == ["invented"]
    assert entries[-1]["settled"] is False
    assert clock[0] >= 2


def test_a_call_log_that_cannot_be_read_does_not_cost_the_events() -> None:
    class Broken:
        async def records(self, sub: str) -> tuple[CallRecord, ...]:
            raise OSError("the call log's disk is gone")

    store, bus = InMemoryRunStore(), EventBus()
    recorder = AuditRecorder(store, Broken(), settle=timedelta(0))
    recorder.attach(bus)
    for event in (_started(0), _called(0, "t/a", "c1"), _finished()):
        bus.publish(event)
    asyncio.run(recorder.flush(RUN))
    entries = _audit(store)
    assert [e["kind"] for e in entries] == [
        "phase_started",
        "tool_called",
        "run_finished",
        "audit_reconciliation",
    ]
    summary = entries[-1]
    assert summary["settled"] is False
    assert "the call log's disk is gone" in str(summary["call_log_error"])


def _model(
    sub: str, seconds: int, usd: str, *, role: str = "r1", status: CallStatus = CallStatus.OK
) -> CallRecord:
    from decimal import Decimal

    from governor_core.types.cost import Cost

    return CallRecord(
        sub=sub,
        jti=f"{sub}-jti",
        kind=CallKind.MODEL,
        status=status,
        occurred_at=T0 + timedelta(seconds=seconds),
        model="claude-haiku-5-5" if status is CallStatus.OK else None,
        role=role,
        cost=Cost(usd=Decimal(usd)),
    )


def test_model_calls_are_counted_and_priced_by_role_and_not_matched_to_tool_reports() -> None:
    """Plan 3.3: the LLM listener's records are the run's cost of record."""
    from decimal import Decimal

    events: list[DomainEvent] = [_started(0), _called(0, "t/a", "c1"), _started(1)]
    records = {
        P0: (
            _model(P0, 1, "0.002"),
            _record(P0, "t/a", 2),
            _model(P0, 3, "0.001"),
            _model(P0, 4, "0", status=CallStatus.DENIED),
        ),
        P1: (_model(P1, 5, "0.004", role="r2"),),
    }
    result = reconcile(RUN, events, records)
    assert not result.omitted and not result.invented
    assert (result.gateway_calls, result.worker_calls) == (1, 1)
    assert result.model_calls == 4
    assert result.model_cost_usd == Decimal("0.007")
    assert result.model_cost_by_role == {"r1": Decimal("0.003"), "r2": Decimal("0.004")}
    summary = result.summary(RUN, settled=True)
    assert summary["model_cost_usd"] == "0.007"
    assert summary["model_cost_by_role"] == {"r1": "0.003", "r2": "0.004"}
