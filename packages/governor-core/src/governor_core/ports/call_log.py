"""The ``CallLog`` port: the gateway's record of each tool and model call (architecture 7.1).

This is the system of record for calls. The engine reads it by token
``sub`` for the budget check at every token refresh, and its audit
subscriber compares it with the worker's (untrusted) events.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import Protocol, Self, runtime_checkable

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from governor_core.budget import Spend
from governor_core.fail_mode import FailMode
from governor_core.policy.names import QualifiedTool
from governor_core.registry import Port
from governor_core.types.cost import Cost

__all__ = [
    "CALL_LOG_PORT",
    "CallKind",
    "CallLog",
    "CallLogWriter",
    "CallRecord",
    "CallStatus",
    "InMemoryCallLog",
    "spend_of",
]


class CallKind(StrEnum):
    TOOL = "tool"
    MODEL = "model"


class CallStatus(StrEnum):
    OK = "ok"
    DENIED = "denied"
    """Refused by policy (agentgateway logs ``reason: Authorization``)."""
    ERROR = "error"
    LIMITED = "limited"
    """Refused by a tool-call limit before any tool was chosen.

    agentgateway logs such a refusal with ``reason: RateLimit`` and no MCP
    method or tool, so the record names no tool. Budgets do not count it
    (the limit was spent already); the audit uses it to explain a worker's
    report of an over-budget call.
    """
    UNROUTED = "unrouted"
    """A ``tools/call`` the gateway could route to no target, so the record names no tool.

    A model may name a target that does not exist (``target/eval_report``,
    seen in a live run, plan 2.6). agentgateway answers HTTP 500 ``unknown
    service target`` and logs the call with ``reason: MCP`` and no tool.
    It counts against the budget like any refused call (the gateway took the
    attempt); the audit uses it to explain a worker's report of a failed call.
    """


_NO_TOOL = frozenset({CallStatus.LIMITED, CallStatus.UNROUTED})
"""The statuses whose records name no tool: the gateway logged none."""


class CallRecord(BaseModel):
    """One call as the gateway logged it. A tool record names its tool, a model
    record its model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sub: str = Field(min_length=1)
    jti: str = Field(min_length=1)
    kind: CallKind
    status: CallStatus
    occurred_at: AwareDatetime
    tool: QualifiedTool | None = None
    model: str | None = None
    job_status: bool = False
    """A job-status poll, which budgets do not count."""
    cost: Cost = Cost()

    @model_validator(mode="after")
    def _subject_fits_kind(self) -> Self:
        if self.status in _NO_TOOL:
            if self.kind is not CallKind.TOOL or self.tool is not None or self.job_status:
                raise ValueError(
                    f"a {self.status.value} record is a tool call record that names no tool"
                )
            return self
        if self.kind is CallKind.TOOL and (self.tool is None or self.model is not None):
            raise ValueError("a tool call record names a tool and no model")
        if self.kind is CallKind.MODEL and (self.model is None or self.tool is not None):
            raise ValueError("a model call record names a model and no tool")
        if self.job_status and self.kind is not CallKind.TOOL:
            raise ValueError("only a tool call can be a job-status poll")
        return self


@runtime_checkable
class CallLog(Protocol):
    async def records(self, sub: str) -> tuple[CallRecord, ...]:
        """Every call made with tokens of subject ``sub``, oldest first."""
        ...


@runtime_checkable
class CallLogWriter(Protocol):
    """A call log the gateway's records are appended to as they arrive.

    The engine's access-log receiver (plan 2.3) appends each tool call the
    gateway streams to it; the reader side is :class:`CallLog`.
    """

    def append(self, record: CallRecord) -> None: ...


def spend_of(records: Iterable[CallRecord]) -> Spend:
    """What ``records`` count against a budget.

    Model calls are turns and carry the cost. Tool calls count, denied and
    unrouted ones included (the gateway took the attempt), except job-status
    polls and limit refusals (the limit was already spent).
    """
    total = Spend()
    for record in records:
        if record.status is CallStatus.LIMITED:
            continue
        if record.kind is CallKind.MODEL:
            total = total + Spend(turns=1, cost_usd=record.cost.usd)
        elif not record.job_status:
            total = total + Spend(tool_calls=1, cost_usd=record.cost.usd)
    return total


class InMemoryCallLog:
    """The stub adapter: records appended by the caller, read back by subject."""

    def __init__(self) -> None:
        self._records: list[CallRecord] = []

    def append(self, record: CallRecord) -> None:
        self._records.append(record)

    async def records(self, sub: str) -> tuple[CallRecord, ...]:
        return tuple(r for r in self._records if r.sub == sub)


CALL_LOG_PORT = Port[CallLog](name="call_log", fail_mode=FailMode.CLOSED)
"""The audit and the binding budget check read it, so it has no "off" mode."""
