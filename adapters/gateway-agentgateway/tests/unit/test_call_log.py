"""``AccessLogCallLog``: deduplication, ordering, the file, and the entry point."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from governor_core.errors import AdapterStartError
from governor_core.policy.names import QualifiedTool
from governor_core.ports.call_log import (
    CALL_LOG_PORT,
    CallKind,
    CallLog,
    CallLogWriter,
    CallRecord,
    CallStatus,
    spend_of,
)
from governor_core.registry import Registry
from governor_gateway_agentgateway import AccessLogCallLog, CallLogFileError

T0 = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)
SUB = "run-a/phase-0"


def _call(seconds: float, *, tool: str = "t/a", status: CallStatus = CallStatus.OK) -> CallRecord:
    return CallRecord(
        sub=SUB,
        jti="jti-1",
        kind=CallKind.TOOL,
        status=status,
        occurred_at=T0 + timedelta(seconds=seconds),
        tool=QualifiedTool.parse(tool),
    )


def _records(log: CallLog, sub: str = SUB) -> tuple[CallRecord, ...]:
    return asyncio.run(log.records(sub))


def test_a_retried_export_is_counted_once() -> None:
    log = AccessLogCallLog()
    first, second = _call(1), _call(2)
    for record in (first, second, first, second):  # the export sent twice
        log.append(record)
    assert _records(log) == (first, second)
    assert spend_of(_records(log)).tool_calls == 2


def test_two_calls_that_differ_only_in_time_are_both_kept() -> None:
    log = AccessLogCallLog()
    log.append(_call(1))
    log.append(_call(1.000001))
    assert len(_records(log)) == 2


def test_records_are_kept_oldest_first_whatever_the_arrival_order() -> None:
    log = AccessLogCallLog()
    late, early = _call(5), _call(1)
    log.append(late)
    log.append(early)
    assert _records(log) == (early, late)


def test_a_limit_refusal_is_kept_and_not_counted() -> None:
    log = AccessLogCallLog()
    limited = CallRecord(
        sub=SUB, jti="jti-1", kind=CallKind.TOOL, status=CallStatus.LIMITED, occurred_at=T0
    )
    log.append(limited)
    log.append(limited)
    assert _records(log) == (limited,)
    assert spend_of(_records(log)).tool_calls == 0


def test_the_file_keeps_records_across_a_restart_without_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    log = AccessLogCallLog(path)
    log.append(_call(1))
    log.append(_call(2))
    log.close()
    again = AccessLogCallLog(path)
    again.append(_call(2))  # a retried export after the restart
    again.append(_call(3))
    again.close()
    assert [r.occurred_at for r in _records(AccessLogCallLog(path))] == [
        T0 + timedelta(seconds=s) for s in (1, 2, 3)
    ]
    assert len(path.read_text("utf-8").splitlines()) == 3


def test_a_line_cut_short_at_the_end_is_dropped(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    good = _call(1)
    path.write_text(good.model_dump_json() + "\n" + good.model_dump_json()[:20], "utf-8")
    log = AccessLogCallLog(path)
    assert _records(log) == (good,)
    log.append(_call(2))
    log.close()
    assert len(_records(AccessLogCallLog(path))) == 2


def test_a_complete_last_line_without_a_newline_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text(_call(1).model_dump_json(), "utf-8")
    log = AccessLogCallLog(path)
    log.append(_call(2))
    log.close()
    assert len(_records(AccessLogCallLog(path))) == 2


def test_a_damaged_line_before_the_end_stops_the_start(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    path.write_text("not json\n" + _call(1).model_dump_json() + "\n", "utf-8")
    with pytest.raises(CallLogFileError, match="line 1"):
        AccessLogCallLog(path)


def test_the_entry_point_builds_the_adapter(tmp_path: Path) -> None:
    registry = Registry(CALL_LOG_PORT)
    built = registry.create("agentgateway", {"path": str(tmp_path / "calls.jsonl")})
    assert isinstance(built, AccessLogCallLog)
    log: object = built
    assert isinstance(log, CallLogWriter)
    assert isinstance(registry.create("agentgateway"), AccessLogCallLog)


def test_the_entry_point_refuses_a_missing_directory(tmp_path: Path) -> None:
    registry = Registry(CALL_LOG_PORT)
    with pytest.raises(AdapterStartError) as raised:
        registry.create("agentgateway", {"path": str(tmp_path / "none" / "calls.jsonl")})
    assert isinstance(raised.value.__cause__, NotADirectoryError)
