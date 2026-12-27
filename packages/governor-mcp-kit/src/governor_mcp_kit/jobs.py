"""The job manager for slow tools.

Ported from GOVERNOR's ``governor_server/jobs.py``: a slow tool returns a job
handle at once and runs in the background, so the server stays free to
answer polls; each job reports progress (including the last line it printed
to stdout), its current and peak memory, and fails with GOVERNOR's message
when it passes the job timeout. Finished jobs are pruned an hour after they
end.

What the kit adds (plan 1.1):

- **Cancellation is real.** GOVERNOR's timeout only marked a job failed. Here
  every job writes through a :class:`~governor_mcp_kit.ledger.LedgerHandle`
  that the manager closes on cancel or timeout, so a late write is dropped.
  :meth:`JobManager.cancel_all` (behind the engine's ``close_visit``) returns
  once every unfinished job has stopped: a child job's process has been
  killed and reaped, and a thread job's handle is closed. Python cannot stop
  a thread, so a thread job may keep computing for a while, but it can no
  longer change the ledger, and its next progress report raises
  :class:`JobCancelledError`, so a tool that reports progress stops there.
- **Two modes** (decision record 0005). :attr:`JobMode.THREAD` runs the tool
  in a thread with its own event loop, as GOVERNOR did, for short slow tools.
  :attr:`JobMode.CHILD` runs it in a spawned child process
  (:mod:`governor_mcp_kit.child`), for long fits and searches, which the
  manager kills.
- **Results keep structured content** (open review finding 12) and the
  error flag: a finished job's result is the tool's
  :class:`~governor_mcp_kit.schemas.ToolOutput`, rendered as an inline call
  would be. A job that ends in an error result, or a :class:`ToolFailure`,
  is ``complete`` with that result, so a refusal code reaches the gates. A
  job that raises anything else is ``failed``, as in GOVERNOR.
- **Writes are atomic** (open review finding 9): a job's staged writes are
  applied together when it completes without an error, and dropped
  otherwise.
"""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import psutil

from governor_mcp_kit.ledger import LedgerClosedError, LedgerHandle
from governor_mcp_kit.protocol import JobMode, JobState, JobStatus
from governor_mcp_kit.schemas import ToolFailure, ToolOutput, render

__all__ = [
    "DEFAULT_JOB_TIMEOUT",
    "Job",
    "JobCancelledError",
    "JobControl",
    "JobManager",
    "JobWork",
    "RssSampler",
    "psutil_rss",
]

logger = logging.getLogger(__name__)

DEFAULT_JOB_TIMEOUT = 14400.0
"""Seconds a job may run (GOVERNOR's default, four hours). ``--job-timeout`` sets it."""

PRUNE_AGE = 3600.0
"""Finished jobs older than this, in seconds, are pruned on each submit."""

RSS_POLL_INTERVAL = 10.0
RSS_WARN_FRACTION = 0.80


class JobCancelledError(RuntimeError):
    """Raised by a cancelled job's progress callback, so a cooperative tool stops."""


class RssSampler(Protocol):
    def __call__(self, pid: int | None) -> float | None:
        """Resident memory in MB of ``pid`` (or of this process if ``None``), or ``None``."""
        ...


def psutil_rss(pid: int | None) -> float | None:
    """Resident memory in MB, by psutil. A child's figure includes its own children."""
    try:
        process = psutil.Process(pid)
        rss = process.memory_info().rss
        if pid is not None:
            rss += sum(child.memory_info().rss for child in process.children(recursive=True))
    except psutil.Error:
        return None
    return float(rss) / (1024 * 1024)


def _total_memory_mb() -> float:
    return float(psutil.virtual_memory().total) / (1024 * 1024)


class JobControl(Protocol):
    """What a job's work may call while it runs."""

    def progress(self, message: str) -> None:
        """Update the job's visible progress. Raises :class:`JobCancelledError` once cancelled."""
        ...

    def set_pid(self, pid: int) -> None:
        """Record the child process the job runs in, so its memory is sampled."""
        ...


type JobWork = Callable[[JobControl], Awaitable[ToolOutput]]
"""A job's body. In :attr:`JobMode.THREAD` it runs on its thread's own event loop."""


@dataclass(eq=False)
class Job:
    """One background tool execution."""

    id: str
    tool_name: str
    mode: JobMode
    handle: LedgerHandle
    state: JobState = JobState.PENDING
    output: ToolOutput | None = None
    error: str | None = None
    progress_text: str | None = None
    current_rss_mb: float = 0.0
    peak_rss_mb: float = 0.0
    pid: int | None = None
    created_at: float = 0.0
    started_at: float | None = None
    completed_at: float | None = None
    _task: asyncio.Task[None] | None = field(default=None, repr=False)

    def progress(self, message: str) -> None:
        # Only a thread job needs the cooperative stop: the kit kills a child job itself,
        # and raising inside the child runner's stdout reader would misreport the cancel.
        if self.mode is JobMode.THREAD and not self.handle.is_open:
            raise JobCancelledError(f"job {self.id} ({self.tool_name}) was stopped")
        self.progress_text = message
        logger.info("[%s] %s (job %s)", self.tool_name, message, self.id)

    def set_pid(self, pid: int) -> None:
        self.pid = pid

    def status(self) -> JobStatus:
        """The wire form of this job's status."""
        return JobStatus(
            status=self.state,
            result=render(self.output) if self.state is JobState.COMPLETE and self.output else None,
            error=self.error,
            progress=self.progress_text,
            job_id=self.id,
            tool_name=self.tool_name,
            current_rss_mb=round(self.current_rss_mb, 1),
            peak_rss_mb=round(self.peak_rss_mb, 1),
        )


class _StdoutRouter(io.TextIOBase):
    """Sends writes from a job's thread to that job; every other write to the real stdout.

    Installed while any thread job runs, and removed after the last one, if
    nothing else has replaced ``sys.stdout`` meanwhile.
    """

    # Any: the stream being wrapped is whatever sys.stdout was.
    def __init__(self, original: Any) -> None:
        super().__init__()
        self.original = original
        self._sinks: dict[int, Callable[[str], None]] = {}
        self._lock = threading.Lock()

    def write(self, s: str) -> int:
        with self._lock:
            sink = self._sinks.get(threading.get_ident())
        if sink is None:
            return int(self.original.write(s))
        sink(s)
        return len(s)

    def flush(self) -> None:
        self.original.flush()

    def register(self, ident: int, sink: Callable[[str], None]) -> None:
        with self._lock:
            self._sinks[ident] = sink

    def unregister(self, ident: int) -> None:
        with self._lock:
            self._sinks.pop(ident, None)

    @property
    def idle(self) -> bool:
        with self._lock:
            return not self._sinks


_router_lock = threading.Lock()


def _capture_stdout(job: Job) -> Callable[[], None]:
    """Route this thread's stdout to ``job``'s progress; return the function that undoes it."""
    import sys

    with _router_lock:
        router = sys.stdout if isinstance(sys.stdout, _StdoutRouter) else None
        if router is None:
            router = _StdoutRouter(sys.stdout)
            sys.stdout = router
    buffer: list[str] = []

    def sink(text: str) -> None:
        buffer.append(text)
        lines = [line.strip() for line in "".join(buffer).splitlines() if line.strip()]
        if lines:
            job.progress_text = lines[-1]
        if len(buffer) > 64:
            buffer[:] = ["\n".join(lines[-1:])]

    ident = threading.get_ident()
    router.register(ident, sink)

    def undo() -> None:
        router.unregister(ident)
        with _router_lock:
            if router.idle and sys.stdout is router:
                sys.stdout = router.original

    return undo


class JobManager:
    """Runs jobs in the background and tracks their status. Runs on the server's event loop.

    ``rss`` samples memory every ``rss_interval`` seconds (``None`` turns
    sampling off); ``clock`` and ``new_id`` are injected for tests.
    """

    def __init__(
        self,
        *,
        max_job_duration: float = DEFAULT_JOB_TIMEOUT,
        rss: RssSampler | None = psutil_rss,
        rss_interval: float = RSS_POLL_INTERVAL,
        clock: Callable[[], float] = time.monotonic,
        new_id: Callable[[], str] | None = None,
    ) -> None:
        if max_job_duration <= 0:
            raise ValueError("max_job_duration must be positive")
        self._max_duration = max_job_duration
        self._rss = rss
        self._rss_interval = rss_interval
        self._clock = clock
        self._new_id = new_id or (lambda: f"job-{uuid.uuid4().hex[:12]}")
        self._jobs: dict[str, Job] = {}

    @property
    def max_job_duration(self) -> float:
        return self._max_duration

    async def submit(
        self, tool_name: str, mode: JobMode, handle: LedgerHandle, work: JobWork
    ) -> Job:
        """Start ``work`` in the background and return its job at once."""
        self._prune()
        job = Job(
            id=self._new_id(),
            tool_name=tool_name,
            mode=mode,
            handle=handle,
            created_at=self._clock(),
        )
        if job.id in self._jobs:
            raise ValueError(f"job id {job.id!r} is already in use")
        self._jobs[job.id] = job
        job._task = asyncio.create_task(self._run(job, work), name=f"job {job.id}")
        logger.info("Submitted job %s (%s, %s)", job.id, tool_name, mode.value)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list_active(self) -> list[Job]:
        """Jobs that are pending or running."""
        return [job for job in self._jobs.values() if not job.state.finished]

    def list_all(self) -> list[Job]:
        return list(self._jobs.values())

    async def wait(self, job_id: str) -> Job:
        """Wait for a job to finish (for tests and in-process callers)."""
        job = self._jobs[job_id]
        if job._task is not None:
            await asyncio.shield(job._task)
        return job

    async def cancel_all(self, reason: str = "the phase visit ended") -> list[str]:
        """Stop every unfinished job and return the ids of those cancelled.

        Every handle is closed first, so no job can commit once this starts.
        It returns once each job's task has finished: child processes are
        killed and reaped, and thread jobs can no longer write.
        """
        active = self.list_active()
        for job in active:
            await job.handle.close()
        tasks = [job._task for job in active if job._task is not None]
        for task in tasks:
            task.cancel(reason)
        if tasks:
            await asyncio.wait(tasks)
        cancelled = [job.id for job in active if job.state is JobState.CANCELLED]
        for job in active:
            if job.state is JobState.CANCELLED and job.error is None:
                job.error = f"Job {job.id} ({job.tool_name}) was cancelled: {reason}."
        return cancelled

    # ----- internal -------------------------------------------------------------

    async def _run(self, job: Job, work: JobWork) -> None:
        job.state = JobState.RUNNING
        job.started_at = self._clock()
        logger.info("Job %s (%s) started (%s)", job.id, job.tool_name, job.mode.value)
        monitor = asyncio.create_task(self._monitor(job)) if self._rss is not None else None
        try:
            async with asyncio.timeout(self._max_duration):
                if job.mode is JobMode.THREAD:
                    output = await self._in_thread(job, work)
                else:
                    output = await work(job)
            await self._finish(job, output)
        except TimeoutError:
            await job.handle.close()
            job.state = JobState.FAILED
            elapsed = self._clock() - (job.started_at or self._clock())
            job.error = (
                f"Job {job.id} ({job.tool_name}) timed out after {elapsed:.0f}s "
                f"(limit: {self._max_duration:.0f}s). Peak RSS: {job.peak_rss_mb:.0f}MB."
            )
            logger.error(job.error)
        except asyncio.CancelledError:
            await job.handle.close()
            if job.handle.committed and job.output is not None:
                # The cancel arrived after the commit: the writes are in, so the job is complete.
                job.state = JobState.COMPLETE
            else:
                job.state = JobState.CANCELLED
        except ToolFailure as failure:
            await self._finish(job, failure.output())
        except (LedgerClosedError, JobCancelledError) as exc:
            await job.handle.close()
            job.state = JobState.CANCELLED
            job.error = str(exc)
        except Exception as exc:
            await job.handle.close()
            job.state = JobState.FAILED
            job.error = f"{type(exc).__name__}: {exc}"
            logger.exception("Job %s (%s) failed", job.id, job.tool_name)
        finally:
            if monitor is not None:
                monitor.cancel()
            job.completed_at = self._clock()

    async def _finish(self, job: Job, output: ToolOutput) -> None:
        """Commit a successful job's writes; drop an error result's. Then mark it complete."""
        job.output = output
        if output.is_error:
            await job.handle.close()
        elif not await job.handle.commit():
            # The handle closed first: the job was stopped as it finished.
            job.state = JobState.CANCELLED
            job.error = f"Job {job.id} ({job.tool_name}) was stopped before its writes applied."
            job.output = None
            return
        job.state = JobState.COMPLETE
        logger.info("Job %s (%s) complete: %s", job.id, job.tool_name, output.message[:120])

    @staticmethod
    async def _in_thread(job: Job, work: JobWork) -> ToolOutput:
        """Run ``work`` on its own event loop in a worker thread, capturing its stdout."""

        def run() -> ToolOutput:
            undo = _capture_stdout(job)
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(work(job))
            finally:
                loop.close()
                undo()

        return await asyncio.to_thread(run)

    async def _monitor(self, job: Job) -> None:
        """Sample the job's memory until it ends; warn once past 80% of system memory."""
        assert self._rss is not None
        warn_mb = _total_memory_mb() * RSS_WARN_FRACTION
        warned = False
        while True:
            rss = self._rss(job.pid if job.mode is JobMode.CHILD else None)
            if rss is not None:
                job.current_rss_mb = rss
                job.peak_rss_mb = max(job.peak_rss_mb, rss)
                if rss > warn_mb and not warned:
                    logger.warning(
                        "Job %s (%s): RSS %.0fMB exceeds %.0f%% of system memory",
                        job.id,
                        job.tool_name,
                        rss,
                        RSS_WARN_FRACTION * 100,
                    )
                    warned = True
            await asyncio.sleep(self._rss_interval)

    def _prune(self) -> None:
        now = self._clock()
        expired = [
            job_id
            for job_id, job in self._jobs.items()
            if job.state.finished
            and job.completed_at is not None
            and now - job.completed_at > PRUNE_AGE
        ]
        for job_id in expired:
            del self._jobs[job_id]
