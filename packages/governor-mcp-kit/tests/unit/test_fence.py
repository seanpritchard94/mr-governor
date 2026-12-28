"""The visit fence on its own: what a drain reports, with no server and no wall-clock waits."""

import asyncio

from governor_mcp_kit.fence import VisitFence
from governor_mcp_kit.ledger import LedgerHandle, StateLedger


def handle() -> LedgerHandle:
    return LedgerHandle(StateLedger(), label="kit/test")


def test_a_call_that_finished_between_close_and_drain_is_reported_as_finished() -> None:
    async def body() -> tuple[int, int]:
        fence = VisitFence()
        fence.open(0, "run-1/phase-0")
        async with fence.track(handle()):
            fence.close()
        # The call is done before the drain starts, as when cancelling jobs is slow.
        report = await fence.drain(timeout=1.0)
        return report.finished, report.abandoned

    assert asyncio.run(body()) == (1, 0)


def test_a_drain_reports_only_the_calls_of_the_visit_it_closed() -> None:
    async def body() -> list[tuple[int, int]]:
        fence = VisitFence()
        reports = []
        for visit in range(2):
            fence.open(visit, f"run-1/phase-{visit}")
            async with fence.track(handle()):
                fence.close()
            report = await fence.drain(timeout=1.0)
            reports.append((report.finished, report.abandoned))
        # A drain with no calls in flight at the close reports nothing.
        fence.open(2, "run-1/phase-2")
        fence.close()
        report = await fence.drain(timeout=1.0)
        reports.append((report.finished, report.abandoned))
        return reports

    assert asyncio.run(body()) == [(1, 0), (1, 0), (0, 0)]


def test_a_call_still_running_at_the_timeout_is_abandoned_and_its_handle_closed() -> None:
    async def body() -> tuple[int, int, bool]:
        fence = VisitFence()
        fence.open(0, "run-1/phase-0")
        stuck, release = handle(), asyncio.Event()

        async def call() -> None:
            async with fence.track(stuck):
                await release.wait()

        task = asyncio.create_task(call())
        while fence.in_flight == 0:
            await asyncio.sleep(0)
        fence.close()
        report = await fence.drain(timeout=0)
        release.set()
        await task
        return report.finished, report.abandoned, stuck.is_open

    assert asyncio.run(body()) == (0, 1, False)


def test_closing_a_closed_fence_keeps_the_first_closes_calls() -> None:
    async def body() -> tuple[int, int]:
        fence = VisitFence()
        fence.open(0, "run-1/phase-0")
        async with fence.track(handle()):
            fence.close()
        fence.close()  # an overlapping cancel_jobs, after the call finished
        report = await fence.drain(timeout=1.0)
        return report.finished, report.abandoned

    assert asyncio.run(body()) == (1, 0)
