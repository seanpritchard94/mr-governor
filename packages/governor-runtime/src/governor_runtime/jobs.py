"""The job-handle convention a session polls (architecture 7.1, "Long-running jobs").

A slow tool answers with a *job handle*: structured content holding only a
``job_id``. The session then calls the same target's job-status tool with
that id until the job is complete or failed, and returns the job's result
as if the tool had answered directly. Polling costs no model turn and is
never counted against the tool-call budget.

This is the same wire shape as the testkit's fake gateway
(``governor_testkit.gateway.jobs``), with GOVERNOR's adaptive poll
intervals. A finished job carries the tool's structured content, not only
its text, so a refusal code survives a job (review queue, open finding 12).
The MCP kit (plan 1.1) owns the convention; this is the smallest stand-in
until it lands, and must follow it (review queue, 1.5).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum

import anyio
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolResult

__all__ = [
    "DEFAULT_POLL_INTERVALS",
    "JOB_STATUS_TOOL",
    "JobHandle",
    "JobPolling",
    "JobResult",
    "JobState",
    "JobStatus",
]

JOB_STATUS_TOOL = "get_job_status"
"""The job-status tool's bare name on every target built on the MCP kit."""

DEFAULT_POLL_INTERVALS: tuple[float, ...] = (2, 2, 5, 5, 10, 10, 15, 15, 30)
"""GOVERNOR's ``_POLL_INTERVALS``: ramp from 2 s, then poll every 30 s."""


class JobState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"


class JobHandle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(min_length=1)


class JobResult(BaseModel):
    """A finished job's result: what the tool would have returned inline."""

    # Read from a tool server, which may add fields: ignore them.
    model_config = ConfigDict(extra="ignore", frozen=True)

    text: str = ""
    structured_content: JsonObject | None = None


class JobStatus(BaseModel):
    """What the job-status tool returns as its structured content."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    status: JobState
    result: JobResult | None = None
    error: str | None = None
    progress: str | None = None


async def _sleep(seconds: float) -> None:
    await anyio.sleep(seconds)


@dataclass(frozen=True, slots=True)
class JobPolling:
    """How a session recognises a job handle and polls it.

    ``sleep`` is injected so tests never wait. The visit's deadline bounds
    polling (the runtime times out the whole call); ``max_wait_seconds`` is
    a backstop for a caller with no deadline, as GOVERNOR's 5-hour job
    timeout was. A poll that fails on the transport is retried, since a
    status read is idempotent, up to ``max_poll_failures`` times in a row.
    """

    status_tool: str = JOB_STATUS_TOOL
    intervals: tuple[float, ...] = DEFAULT_POLL_INTERVALS
    max_wait_seconds: float = 5 * 60 * 60
    max_poll_failures: int = 3
    sleep: Callable[[float], Awaitable[None]] = field(default=_sleep)

    def interval(self, poll: int) -> float:
        """Seconds to wait before poll number ``poll`` (from 0)."""
        return self.intervals[min(poll, len(self.intervals) - 1)]

    def handle(self, result: ToolResult) -> JobHandle | None:
        """The job handle in ``result``, if it is one."""
        content = result.structured_content
        if result.is_error or content is None or set(content) != {"job_id"}:
            return None
        try:
            return JobHandle.model_validate(content)
        except ValidationError:
            return None

    def status(self, result: ToolResult) -> JobStatus | None:
        """The job status in a status tool's ``result``, or ``None`` if it is not one."""
        if result.is_error or result.structured_content is None:
            return None
        try:
            return JobStatus.model_validate(result.structured_content)
        except ValidationError:
            return None
