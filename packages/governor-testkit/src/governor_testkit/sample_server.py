"""A tiny MCP server for the ``ToolSession`` contract suite and the fake gateway's tests.

It is a real MCP server (the MCP SDK's ``MCPServer``), so a session reaches
it through real ``tools/list`` and ``tools/call`` messages. Mount it under
the target :data:`SAMPLE_TARGET`. Its tools:

- ``echo(text)``: returns ``text`` as text and as structured content.
- ``fail(reason)``: a tool error (``isError``), not a protocol error.
- ``secret()``: an ordinary tool, which the contract's role does not grant.
- ``slow(text, polls)``: a job tool. It returns a job handle, and the job
  finishes with ``echo``'s result after ``polls`` status polls.
- ``get_job_status(job_id)``: the job-status tool
  (:mod:`governor_testkit.gateway.jobs`).

An adapter package can mount the same server behind its own gateway to run
the ``ToolSession`` contract (:mod:`governor_testkit.contracts.tools`).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict

from governor_testkit.gateway.jobs import JobHandle, JobResult, JobState, JobStatus

__all__ = ["SAMPLE_TARGET", "Echoed", "sample_server"]

SAMPLE_TARGET = "contract"


class Echoed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str


@dataclass(slots=True)
class _Job:
    text: str
    polls_left: int


def sample_server(*, name: str = SAMPLE_TARGET) -> MCPServer:
    """A fresh server, with its own job table."""
    server: MCPServer = MCPServer(name, log_level="WARNING")
    jobs: dict[str, _Job] = {}
    ids = itertools.count(1)

    @server.tool(description="Return the text, as text and as structured content.")
    def echo(text: str) -> Echoed:
        return Echoed(text=text)

    @server.tool(description="Fail with a tool error.")
    def fail(reason: str) -> str:
        raise ToolError(reason)

    @server.tool(description="A tool the contract role does not hold.")
    def secret() -> str:
        return "the role should never see this"

    @server.tool(description="Start a job that echoes the text after some polls.")
    def slow(text: str, polls: int = 2) -> JobHandle:
        job_id = f"job-{next(ids)}"
        jobs[job_id] = _Job(text=text, polls_left=max(polls, 0))
        return JobHandle(job_id=job_id)

    @server.tool(description="The status of a job.")
    def get_job_status(job_id: str) -> JobStatus:
        job = jobs.get(job_id)
        if job is None:
            return JobStatus(status=JobState.FAILED, error=f"no job {job_id}")
        if job.polls_left > 0:
            job.polls_left -= 1
            return JobStatus(status=JobState.RUNNING, progress=f"{job.polls_left} poll(s) to go")
        return JobStatus(
            status=JobState.COMPLETE,
            result=JobResult(text=job.text, structured_content={"text": job.text}),
        )

    return server
