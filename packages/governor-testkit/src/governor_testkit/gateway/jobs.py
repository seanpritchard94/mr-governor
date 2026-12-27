"""How the fake gateway's session recognises a job handle and polls it (architecture 7.1).

The convention itself (job handles, job statuses and the job-status tool's
name) belongs to the MCP kit (:mod:`governor_mcp_kit.protocol`, plan 1.1);
this module re-exports its models and adds :class:`JobProtocol`, the
session-side polling settings. A slow tool returns structured content of
exactly ``{"job_id": ...}``; the session calls the target's job-status tool
until the job is no longer pending or running, and returns the finished
job's result (its text, structured content and error flag) as if the tool
had answered inline. A ``failed`` or ``cancelled`` job becomes an error
result. Each poll is authorized like any call and logged as a job-status
call, which budgets do not count.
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

__all__ = ["JobHandle", "JobProtocol", "JobResult", "JobState", "JobStatus"]


async def _no_wait(seconds: float) -> None:
    # Yield to the event loop, so the server's tasks can run between polls.
    await anyio.sleep(0)


@dataclass(frozen=True, slots=True)
class JobProtocol:
    """How a session recognises a job handle and polls it.

    ``sleep`` is injected (CLAUDE.md, "Pure core, I/O at the edges"); the
    default only yields, so tests never wait on a wall clock. After
    ``max_polls`` unfinished polls the session gives up with an error
    result, as GOVERNOR's client does when its job timeout passes.
    """

    status_tool: str = JOB_STATUS_TOOL
    max_polls: int = 100
    interval_seconds: float = 0.0
    sleep: Callable[[float], Awaitable[None]] = field(default=_no_wait)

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
