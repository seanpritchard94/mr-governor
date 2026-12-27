"""The job manager: ported from GOVERNOR's test_jobs.py, plus real cancellation and child jobs."""

import asyncio
import itertools
import time
from collections.abc import Coroutine
from typing import Any

import pytest

from governor_mcp_kit import child_probe
from governor_mcp_kit.child import ChildFailedError, ChildTask, FunctionRef, run_child
from governor_mcp_kit.jobs import Job, JobControl, JobManager, JobWork
from governor_mcp_kit.ledger import LedgerHandle, StateLedger
from governor_mcp_kit.protocol import JobMode, JobState
from governor_mcp_kit.schemas import ToolFailure, ToolOutput


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


def manager(timeout: float = 10.0) -> JobManager:
    ids = itertools.count(1)
    return JobManager(max_job_duration=timeout, rss=None, new_id=lambda: f"j-{next(ids)}")


def output(message: str) -> JobWork:
    async def work(control: JobControl) -> ToolOutput:
        return ToolOutput(message=message)

    return work


async def submit(
    jobs: JobManager, ledger: StateLedger, work: JobWork, mode: JobMode = JobMode.THREAD
) -> Job:
    return await jobs.submit("tool", mode, LedgerHandle(ledger, label="tool"), work)


# ----- ported --------------------------------------------------------------------


def test_submit_creates_job() -> None:
    async def body() -> Job:
        return await submit(manager(), StateLedger(), output("ok"))

    job = run(body())
    assert job.id == "j-1"
    assert job.tool_name == "tool"


def test_job_completes_with_result() -> None:
    async def body() -> Job:
        jobs = manager()
        job = await submit(jobs, StateLedger(), output("done"))
        return await jobs.wait(job.id)

    job = run(body())
    assert job.state is JobState.COMPLETE
    status = job.status()
    assert status.result is not None and status.result.text == "done"


def test_job_failure_captures_error() -> None:
    async def fail(control: JobControl) -> ToolOutput:
        raise ValueError("something went wrong")

    async def body() -> Job:
        jobs = manager()
        return await jobs.wait((await submit(jobs, StateLedger(), fail)).id)

    job = run(body())
    assert job.state is JobState.FAILED
    assert "ValueError: something went wrong" in (job.error or "")


def test_job_timeout() -> None:
    async def slow(control: JobControl) -> ToolOutput:
        await asyncio.sleep(10)
        return ToolOutput(message="should not reach")

    async def body() -> Job:
        jobs = manager(timeout=0.2)
        return await jobs.wait((await submit(jobs, StateLedger(), slow)).id)

    job = run(body())
    assert job.state is JobState.FAILED
    assert "timed out" in (job.error or "")


def test_get_unknown_job_returns_none() -> None:
    assert manager().get("nonexistent") is None


def test_concurrent_jobs() -> None:
    def work(tag: str) -> JobWork:
        async def body(control: JobControl) -> ToolOutput:
            await asyncio.sleep(0.05)
            return ToolOutput(message=f"done-{tag}")

        return body

    async def body() -> list[str]:
        jobs, ledger = manager(), StateLedger()
        started = [await submit(jobs, ledger, work(tag)) for tag in "abc"]
        done = [await jobs.wait(job.id) for job in started]
        return sorted(job.output.message for job in done if job.output)

    assert run(body()) == ["done-a", "done-b", "done-c"]


# ----- new in the kit ---------------------------------------------------------------


def test_a_job_keeps_structured_content_and_the_error_flag() -> None:
    """Open finding 12: a slow tool's refusal code reaches the gates."""

    async def refuse(control: JobControl) -> ToolOutput:
        raise ToolFailure("refused: resampled split", code="resampled_split")

    async def body() -> Job:
        jobs = manager()
        return await jobs.wait((await submit(jobs, StateLedger(), refuse)).id)

    job = run(body())
    assert job.state is JobState.COMPLETE
    result = job.status().result
    assert result is not None and result.is_error
    assert result.structured_content == {
        "message": "refused: resampled split",
        "refusal_code": "resampled_split",
    }


def test_a_job_commits_its_writes_only_when_it_succeeds() -> None:
    ledger = StateLedger()

    def writer(fail: bool) -> JobWork:
        async def work(control: JobControl) -> ToolOutput:
            job = control
            assert isinstance(job, Job)
            await job.handle.put("train", "resampled")
            await job.handle.put("_config_resampled", True)
            if fail:
                raise RuntimeError("half way")
            return ToolOutput(message="ok")

        return work

    async def body() -> tuple[list[str], list[str]]:
        jobs = manager()
        await jobs.wait((await submit(jobs, ledger, writer(fail=True))).id)
        after_failure = await ledger.list_keys()
        await jobs.wait((await submit(jobs, ledger, writer(fail=False))).id)
        return after_failure, await ledger.list_keys()

    after_failure, after_success = run(body())
    assert after_failure == []
    assert after_success == ["train", "_config_resampled"]


def test_cancel_drops_a_thread_jobs_late_writes_and_stops_it_at_its_next_progress() -> None:
    ledger = StateLedger()
    release = asyncio.Event()
    stopped: list[str] = []

    async def body() -> tuple[Job, list[str]]:
        loop = asyncio.get_running_loop()
        jobs = manager()

        async def work(control: JobControl) -> ToolOutput:
            assert isinstance(control, Job)
            await control.handle.put("early", 1)
            # Block the thread until the test has cancelled the job.
            asyncio.run_coroutine_threadsafe(release.wait(), loop).result()
            try:
                control.progress("still going")
            except Exception as exc:
                stopped.append(type(exc).__name__)
            try:
                await control.handle.put("late", 2)
            except Exception as exc:
                stopped.append(type(exc).__name__)
            return ToolOutput(message="finished anyway")

        job = await submit(jobs, ledger, work)
        await asyncio.sleep(0.05)
        cancelled = await jobs.cancel_all()
        assert cancelled == [job.id]
        release.set()
        await asyncio.sleep(0.1)  # let the thread run on, as a real one would
        return job, await ledger.list_keys()

    job, keys = run(body())
    assert job.state is JobState.CANCELLED
    assert "cancelled" in (job.error or "")
    assert keys == []
    assert stopped == ["JobCancelledError", "LedgerClosedError"]


def test_thread_jobs_report_their_stdout_as_progress() -> None:
    async def chatty(control: JobControl) -> ToolOutput:
        print("iteration 1")
        print("iteration 2")
        assert isinstance(control, Job)
        seen = control.progress_text
        return ToolOutput(message=str(seen))

    async def body() -> Job:
        jobs = manager()
        return await jobs.wait((await submit(jobs, StateLedger(), chatty)).id)

    job = run(body())
    assert job.output is not None and job.output.message == "iteration 2"


def test_finished_jobs_are_pruned_after_an_hour() -> None:
    now = [0.0]
    jobs = JobManager(rss=None, clock=lambda: now[0])

    async def body() -> None:
        old = await submit(jobs, StateLedger(), output("old"))
        await jobs.wait(old.id)
        now[0] = 3601.0
        await submit(jobs, StateLedger(), output("new"))
        assert jobs.get(old.id) is None

    run(body())


def test_memory_is_sampled() -> None:
    jobs = JobManager(rss=lambda pid: 123.0, rss_interval=0.01)

    async def slow(control: JobControl) -> ToolOutput:
        await asyncio.sleep(0.1)
        return ToolOutput(message="ok")

    async def body() -> Job:
        return await jobs.wait((await submit(jobs, StateLedger(), slow)).id)

    assert run(body()).status().peak_rss_mb == 123.0


# ----- the child-process path -----------------------------------------------------


def child_work(fn: Any, **params: Any) -> JobWork:
    async def work(control: JobControl) -> ToolOutput:
        assert isinstance(control, Job)
        done = await run_child(
            ChildTask(
                function=FunctionRef.of(fn),
                params=child_probe.ProbeParams(**params),
                inputs={"dataset": [1, 2, 3]},
            ),
            progress=control.progress,
            on_start=control.set_pid,
        )
        for key, value in done.writes.items():
            await control.handle.put(key, value)
        return done.output

    return work


def test_a_child_job_runs_in_another_process_and_writes_through_the_handle() -> None:
    ledger = StateLedger()

    async def body() -> Job:
        jobs = manager()
        job = await submit(
            jobs, ledger, child_work(child_probe.echo, text="hi", keys=["k"]), JobMode.CHILD
        )
        return await jobs.wait(job.id)

    job = run(body())
    assert job.state is JobState.COMPLETE, job.error
    assert job.output is not None
    assert job.output.data["inputs"] == {"dataset": "[1, 2, 3]"}
    assert job.output.data["pid"] == job.pid
    assert job.output.data["omp_threads"], "the child gets a thread count"
    assert run(ledger.get("k")) == "hi:k"


def test_a_child_that_prints_does_not_break_the_protocol() -> None:
    async def body() -> Job:
        jobs = manager()
        job = await submit(
            jobs, StateLedger(), child_work(child_probe.noisy, text="hi"), JobMode.CHILD
        )
        return await jobs.wait(job.id)

    job = run(body())
    assert job.state is JobState.COMPLETE, job.error


def test_a_child_error_and_a_crash_fail_the_job_not_the_server() -> None:
    async def body() -> tuple[Job, Job]:
        jobs = manager()
        failed = await submit(
            jobs, StateLedger(), child_work(child_probe.fail, text="bad dtype"), JobMode.CHILD
        )
        crashed = await submit(jobs, StateLedger(), child_work(child_probe.crash), JobMode.CHILD)
        return await jobs.wait(failed.id), await jobs.wait(crashed.id)

    failed, crashed = run(body())
    assert failed.state is JobState.FAILED
    assert "ValueError: bad dtype" in (failed.error or "")
    assert crashed.state is JobState.FAILED
    assert "killed by signal" in (crashed.error or "")


def test_cancel_kills_a_child_and_returns_once_it_has_exited() -> None:
    ledger = StateLedger()

    async def body() -> tuple[Job, float]:
        jobs = manager()
        job = await submit(
            jobs, ledger, child_work(child_probe.sleep, seconds=30, keys=["late"]), JobMode.CHILD
        )
        while job.pid is None:
            await asyncio.sleep(0.02)
        started = time.monotonic()
        assert await jobs.cancel_all() == [job.id]
        return job, time.monotonic() - started

    job, took = run(body())
    assert job.state is JobState.CANCELLED
    assert took < 2.0
    assert job.pid is not None
    with pytest.raises(ProcessLookupError):
        import os

        os.kill(job.pid, 0)
    assert run(ledger.list_keys()) == []


def test_a_child_job_times_out_and_is_killed() -> None:
    async def body() -> Job:
        jobs = manager(timeout=1.5)
        job = await submit(
            jobs, StateLedger(), child_work(child_probe.sleep, seconds=30), JobMode.CHILD
        )
        return await jobs.wait(job.id)

    job = run(body())
    assert job.state is JobState.FAILED
    assert "timed out" in (job.error or "")


def test_child_functions_must_be_importable() -> None:
    def nested(inputs: Any, params: Any, progress: Any) -> Any:
        raise AssertionError

    with pytest.raises(ValueError, match="module level"):
        FunctionRef.of(nested)


def test_run_child_reports_a_failure_directly() -> None:
    with pytest.raises(ChildFailedError):
        run(
            run_child(
                ChildTask(
                    function=FunctionRef.of(child_probe.fail), params=child_probe.ProbeParams()
                ),
                progress=lambda _text: None,
            )
        )


def test_a_cancel_that_arrives_during_the_commit_reports_the_job_complete() -> None:
    """The writes went in, so the status must say so (review round 1)."""
    from governor_mcp_kit.ledger import MemoryBackend

    committing = asyncio.Event()

    class SlowCommit(MemoryBackend):
        async def put_many(self, items: Any) -> None:
            committing.set()
            await asyncio.sleep(0.05)
            await super().put_many(items)

    ledger = StateLedger(SlowCommit())

    async def work(control: JobControl) -> ToolOutput:
        assert isinstance(control, Job)
        await control.handle.put("k", 1)
        return ToolOutput(message="done")

    async def body() -> tuple[Job, list[str], list[str]]:
        jobs = JobManager(rss=None)
        job = await jobs.submit("tool", JobMode.CHILD, LedgerHandle(ledger, label="t"), work)
        await committing.wait()
        cancelled = await jobs.cancel_all()
        return job, cancelled, await ledger.list_keys()

    job, cancelled, keys = run(body())
    assert keys == ["k"]
    assert job.state is JobState.COMPLETE
    assert cancelled == []
