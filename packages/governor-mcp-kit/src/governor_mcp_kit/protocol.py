"""The wire conventions every server built on the kit shares (architecture 7.1, "Long-running jobs").

**Job handles.** A job tool returns a *job handle* instead of its result:
structured content of exactly ``{"job_id": ...}``. A ``ToolSession`` then
calls the target's job-status tool (:data:`JOB_STATUS_TOOL`) with that id
until the job is no longer pending or running, and returns the job's result
as if the tool had answered inline. Polling costs no model turn, and the
gateway's call record marks each poll as a job-status call, which budgets do
not count. This follows GOVERNOR's ``MCPClient`` (``job_id`` in the reply,
then ``get_job_status``), with two changes:

- a finished job carries the tool's structured content and its error flag,
  not only its message (open review finding 12), so a refusal code from a
  slow tool such as ``stack_models`` reaches the gates;
- a job can be ``cancelled`` (the engine's ``cancel_jobs``), which a session
  reports as an error result, like ``failed``.

**Tool marks.** Each tool's ``_meta`` carries :data:`META_KEY` with a
:class:`ToolMarks`: whether the tool is engine-only, whether it is the
job-status tool, and whether (and how) it runs as a job. Catalogs, manifests
and gateway adapters read the marks from a listing (:func:`marks_of`), so
every server built on the kit marks its standard tools the same way.

The testkit's fake gateway (``governor_testkit.gateway.jobs``) follows this
module; the gateway adapter (1.5) must too.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from governor_core.types.json import JsonObject

__all__ = [
    "CANCEL_JOBS_TOOL",
    "CONTROL_PLANE_TOOLS",
    "JOB_STATUS_TOOL",
    "LEDGER_SUMMARY_TOOL",
    "LIST_JOBS_TOOL",
    "LOAD_CHECKPOINT_TOOL",
    "META_KEY",
    "OPEN_VISIT_TOOL",
    "SAVE_CHECKPOINT_TOOL",
    "STANDARD_TOOLS",
    "ErrorCode",
    "JobHandle",
    "JobMode",
    "JobResult",
    "JobState",
    "JobStatus",
    "ToolMarks",
    "marks_of",
]

META_KEY = "mr-governor/tool"
"""The ``_meta`` key under which a tool's :class:`ToolMarks` are listed."""

JOB_STATUS_TOOL = "get_job_status"
LIST_JOBS_TOOL = "list_jobs"
LEDGER_SUMMARY_TOOL = "get_ledger_summary"
OPEN_VISIT_TOOL = "open_visit"
CANCEL_JOBS_TOOL = "cancel_jobs"
SAVE_CHECKPOINT_TOOL = "save_checkpoint"
LOAD_CHECKPOINT_TOOL = "load_checkpoint"

CONTROL_PLANE_TOOLS: tuple[str, ...] = (
    OPEN_VISIT_TOOL,
    CANCEL_JOBS_TOOL,
    SAVE_CHECKPOINT_TOOL,
    LOAD_CHECKPOINT_TOOL,
)
"""The kit's engine-only tools, named as the engine calls them
(``governor_core.engine.profile``): the visit fence on every kit target, and
the checkpoint tools on the checkpointed one."""

STANDARD_TOOLS: tuple[str, ...] = (
    JOB_STATUS_TOOL,
    LIST_JOBS_TOOL,
    LEDGER_SUMMARY_TOOL,
    *CONTROL_PLANE_TOOLS,
)
"""Every tool the kit adds to each server. A domain tool may not reuse these names."""


class ErrorCode(StrEnum):
    """The kit's own refusal codes, sent as an error result's ``refusal_code``."""

    INVALID_PARAMS = "invalid_params"
    INVALID_OBJECT_REF = "invalid_object_ref"
    UNKNOWN_TOOL = "unknown_tool"
    VISIT_CLOSED = "visit_closed"
    VISIT_OPEN = "visit_open"
    WRITE_AFTER_CLOSE = "write_after_close"
    TOOL_ERROR = "tool_error"
    NO_RUN_STORE = "no_run_store"
    CHECKPOINT_MISSING = "checkpoint_missing"
    CHECKPOINT_MISMATCH = "checkpoint_mismatch"


class JobMode(StrEnum):
    """Where a job runs (decision record 0005)."""

    THREAD = "thread"
    """A thread of the server, behind a ledger handle that closes on cancel or timeout."""
    CHILD = "child"
    """A spawned child process, which the kit kills on cancel or timeout."""


class ToolMarks(BaseModel):
    """How the kit marks a tool in its listing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine_only: bool = False
    """Only an engine role may hold it (the policy model refuses it in agent roles)."""
    job_status: bool = False
    """The job-status tool, which sessions poll themselves and budgets do not count."""
    job: JobMode | None = None
    """``None`` for a tool that answers inline; otherwise where its job runs."""
    fenced: bool = True
    """Refused while no phase visit is open (the visit fence)."""


def marks_of(meta: Mapping[str, Any] | None) -> ToolMarks:
    """The marks in a listed tool's ``_meta``. A tool with none is an ordinary inline tool.

    Raises :class:`ValueError` if the marks are malformed, so a typo in a
    server fails a catalog build rather than granting a default.
    """
    if not meta or META_KEY not in meta:
        return ToolMarks()
    try:
        return ToolMarks.model_validate(meta[META_KEY])
    except ValidationError as exc:
        raise ValueError(f"malformed {META_KEY!r} marks: {exc}") from exc


class JobState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def finished(self) -> bool:
        return self not in (JobState.PENDING, JobState.RUNNING)


class JobHandle(BaseModel):
    """What a job tool returns as its structured content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(min_length=1)


class JobResult(BaseModel):
    """A finished job's result: what the tool would have returned inline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = ""
    structured_content: JsonObject | None = None
    is_error: bool = False


class JobStatus(BaseModel):
    """What the job-status tool returns as its structured content.

    ``result`` is set once the job is ``complete``; ``error`` once it is
    ``failed`` or ``cancelled``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: JobState
    result: JobResult | None = None
    error: str | None = None
    progress: str | None = None
    job_id: str | None = None
    tool_name: str | None = None
    current_rss_mb: float | None = None
    peak_rss_mb: float | None = None
