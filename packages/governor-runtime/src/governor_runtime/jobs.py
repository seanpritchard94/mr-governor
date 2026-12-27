"""How the runtime's session polls job handles (architecture 7.1, "Long-running jobs").

The convention (job handles, job statuses and the job-status tool's name)
belongs to the MCP kit (:mod:`governor_mcp_kit.protocol`, plan 1.1); this
module re-exports its models and adds :class:`JobPolling`, with GOVERNOR's
adaptive poll intervals. A slow tool answers with structured content of
exactly ``{"job_id": ...}``; the session calls the same target's job-status
tool until the job is no longer pending or running, and returns the finished
job's result (text, structured content and error flag, so a refusal code
survives a job, open finding 12) as if the tool had answered directly. A
``failed`` or ``cancelled`` job becomes an error result. Polling costs no
model turn and is never counted against the tool-call budget.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import anyio
from pydantic import ValidationError

from governor_core.types.tools import ToolResult
from governor_mcp_kit.protocol import (
    JOB_STATUS_TOOL,
    JobHandle,
    JobResult,
    JobState,
    JobStatus,
)

__all__ = [
    "DEFAULT_POLL_INTERVALS",
    "JOB_STATUS_TOOL",
    "JobHandle",
    "JobPolling",
    "JobResult",
    "JobState",
    "JobStatus",
]

DEFAULT_POLL_INTERVALS: tuple[float, ...] = (2, 2, 5, 5, 10, 10, 15, 15, 30)
"""GOVERNOR's ``_POLL_INTERVALS``: ramp from 2 s, then poll every 30 s."""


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
