"""The job-handle convention the fake gateway's session polls (architecture 7.1, "Long-running jobs").

A slow tool returns a *job handle* instead of its result: structured content
holding a ``job_id``. The session then calls the target's job-status tool
with that id until the job is complete or failed, and returns the job's
result as if the tool had answered directly. Polling costs no model turn,
and the gateway's call record marks each poll as a job-status call, which
budgets do not count.

This follows GOVERNOR's ``MCPClient`` (``job_id`` in the reply, then
``get_job_status``), with one change the review queue asks for (open
finding 12): a finished job carries the tool's structured content, not only
its text. The MCP kit (plan 1.1) owns the real convention; when it lands,
it must match :class:`JobStatus`, or this module must follow it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum

import anyio
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolResult

__all__ = ["JobHandle", "JobProtocol", "JobResult", "JobState", "JobStatus"]


class JobState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"


class JobHandle(BaseModel):
    """What a slow tool returns as its structured content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(min_length=1)


class JobResult(BaseModel):
    """A finished job's result: what the tool would have returned inline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = ""
    structured_content: JsonObject | None = None


class JobStatus(BaseModel):
    """What the job-status tool returns as its structured content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: JobState
    result: JobResult | None = None
    error: str | None = None
    progress: str | None = None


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

    status_tool: str = "get_job_status"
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
