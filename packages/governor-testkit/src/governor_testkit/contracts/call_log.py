"""The ``CallLog`` contract: every record of a subject, oldest first, unchanged.

The ``make_call_log`` fixture builds a log that holds the given records in
order (for the agentgateway adapter: by feeding it the access-log lines).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from governor_core.policy.names import QualifiedTool
from governor_core.ports.call_log import CallKind, CallLog, CallRecord, CallStatus
from governor_core.types.cost import Cost
from governor_testkit.contracts._support import run

__all__ = ["CallLogContract", "MakeCallLog", "contract_records"]

type MakeCallLog = Callable[[Sequence[CallRecord]], CallLog]

_T0 = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)


def contract_records() -> list[CallRecord]:
    """Records of two subjects, interleaved, covering every kind and status (a limit refusal too)."""

    def tool(sub: str, seconds: int, status: CallStatus, *, job: bool = False) -> CallRecord:
        return CallRecord(
            sub=sub,
            jti=f"{sub}-jti",
            kind=CallKind.TOOL,
            status=status,
            occurred_at=_T0 + timedelta(seconds=seconds),
            tool=QualifiedTool.parse("contract/get_job_status" if job else "contract/echo"),
            job_status=job,
        )

    model = CallRecord(
        sub="run-a/phase-0",
        jti="run-a/phase-0-jti",
        kind=CallKind.MODEL,
        status=CallStatus.OK,
        occurred_at=_T0 + timedelta(seconds=2),
        model="contract-model",
        cost=Cost(usd=Decimal("0.0125")),
    )
    return [
        tool("run-a/phase-0", 1, CallStatus.OK),
        tool("run-a/phase-1", 1, CallStatus.OK),
        model,
        tool("run-a/phase-0", 3, CallStatus.DENIED),
        tool("run-a/phase-0", 4, CallStatus.OK, job=True),
        tool("run-a/phase-1", 5, CallStatus.ERROR),
        CallRecord(
            sub="run-a/phase-0",
            jti="run-a/phase-0-jti",
            kind=CallKind.TOOL,
            status=CallStatus.LIMITED,
            occurred_at=_T0 + timedelta(seconds=6),
        ),
    ]


class CallLogContract:
    @pytest.fixture
    def make_call_log(self) -> MakeCallLog:
        raise NotImplementedError("override make_call_log")

    def test_satisfies_the_protocol(self, make_call_log: MakeCallLog) -> None:
        assert isinstance(make_call_log([]), CallLog)

    def test_records_of_one_subject_oldest_first(self, make_call_log: MakeCallLog) -> None:
        records = contract_records()
        log = make_call_log(records)
        for sub in ("run-a/phase-0", "run-a/phase-1"):
            assert run(log.records(sub)) == tuple(r for r in records if r.sub == sub)

    def test_an_unknown_subject_has_no_records(self, make_call_log: MakeCallLog) -> None:
        log = make_call_log(contract_records())
        assert run(log.records("run-z/phase-0")) == ()
