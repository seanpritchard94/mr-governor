"""The HTTP phase dispatcher against a scripted worker (httpx2's MockTransport)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx2
import pytest
from pydantic import HttpUrl, SecretStr

from governor_core.engine import DispatchError, finish_tool_spec
from governor_core.events import DomainEvent, Origin, ToolCalled
from governor_core.phase_runs import PhaseRunEnded
from governor_core.ports.runtime import PhaseOutcome, PhaseSpec
from governor_core.types.messages import Section, Source
from governor_engine.dispatcher import HttpPhaseDispatcher, ServerSentEvent, read_events

NOW = "2026-12-27T00:00:00+00:00"


def _spec() -> PhaseSpec:
    return PhaseSpec(
        run_id="run-1",
        phase="Build",
        visit=0,
        system=(Section(text="Build.", source=Source.INSTRUCTION),),
        mcp_url=HttpUrl("http://gateway.invalid/runs/run-1/mcp"),
        token=SecretStr("secret-token"),
        model_tier="standard",
        model="m1",
        triggers=("success",),
        finish_tool=finish_tool_spec(("success",)),
    )


def _called(origin: str = "worker") -> str:
    return json.dumps(
        {
            "kind": "tool_called",
            "run_id": "run-1",
            "origin": origin,
            "occurred_at": NOW,
            "phase": "Build",
            "visit": 0,
            "call_id": "c1",
            "tool": "lab/inspect",
        }
    )


def _sse(*events: tuple[str, str]) -> bytes:
    return "".join(f"event: {e}\ndata: {d}\n\n" for e, d in events).encode()


class Worker:
    def __init__(self, stream: bytes, *, create_status: int = 201) -> None:
        self.stream = stream
        self.create_status = create_status
        self.created: list[dict[str, object]] = []
        self.deleted: list[str] = []
        self.hang = False

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST" and request.url.path == "/phase-runs":
            self.created.append(json.loads(request.content))
            return httpx2.Response(
                self.create_status, json={"id": "pr-1", "events": "/phase-runs/pr-1/events"}
            )
        if request.method == "GET" and request.url.path == "/phase-runs/pr-1/events":
            if self.hang:
                return httpx2.Response(200, content=self._forever())
            return httpx2.Response(200, content=self.stream)
        if request.method == "DELETE" and request.url.path == "/phase-runs/pr-1":
            self.deleted.append("pr-1")
            return httpx2.Response(204)
        return httpx2.Response(404)

    @staticmethod
    async def _forever() -> AsyncIterator[bytes]:
        yield b": started\n\n"
        await asyncio.Event().wait()


def _dispatcher(worker: Worker) -> HttpPhaseDispatcher:
    client = httpx2.AsyncClient(
        base_url="http://worker.invalid", transport=httpx2.MockTransport(worker.handler)
    )
    return HttpPhaseDispatcher(client)


def test_events_reach_the_callback_and_the_outcome_returns() -> None:
    outcome = PhaseOutcome(trigger="success", summary="done")
    ended = PhaseRunEnded(outcome=outcome).model_dump_json()
    worker = Worker(_sse(("tool_called", _called()), ("phase_run_ended", ended)))
    seen: list[DomainEvent] = []
    result = asyncio.run(_dispatcher(worker).dispatch(_spec(), seen.append))
    assert result == outcome
    assert [type(e) for e in seen] == [ToolCalled]
    assert seen[0].origin is Origin.WORKER
    # The token goes to the worker in full; nowhere else.
    assert worker.created[0]["token"] == "secret-token"


@pytest.mark.parametrize(
    ("stream", "message"),
    [
        (
            _sse(("phase_run_failed", json.dumps({"kind": "phase_run_failed", "error": "down"}))),
            "down",
        ),
        (_sse(("phase_run_cancelled", json.dumps({"kind": "phase_run_cancelled"}))), "cancelled"),
        (_sse(("tool_called", _called())), "without an outcome"),
        (_sse(("phase_run_ended", "{not json")), "malformed"),
        (_sse(("tool_called", _called(origin="engine"))), "origin"),
    ],
)
def test_a_bad_stream_is_a_dispatch_error_and_stops_the_worker(stream: bytes, message: str) -> None:
    worker = Worker(stream)
    with pytest.raises(DispatchError, match=message):
        asyncio.run(_dispatcher(worker).dispatch(_spec(), lambda e: None))
    assert worker.deleted == ["pr-1"]


def test_a_refused_create_is_a_dispatch_error() -> None:
    worker = Worker(b"", create_status=503)
    with pytest.raises(DispatchError, match="503"):
        asyncio.run(_dispatcher(worker).dispatch(_spec(), lambda e: None))


def test_cancelling_a_dispatch_cancels_the_phase_run() -> None:
    worker = Worker(b"")
    worker.hang = True

    async def scenario() -> None:
        task = asyncio.create_task(_dispatcher(worker).dispatch(_spec(), lambda e: None))
        while not worker.created:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert worker.deleted == ["pr-1"]


def test_the_event_parser_follows_the_sse_framing() -> None:
    async def lines() -> AsyncIterator[str]:
        for line in [": comment", "event: a", "data: 1", "data: 2", "", "data: tail"]:
            yield line

    async def collect() -> list[ServerSentEvent]:
        return [e async for e in read_events(lines())]

    events = asyncio.run(collect())
    assert [(e.event, e.data) for e in events] == [("a", "1\n2"), ("message", "tail")]
