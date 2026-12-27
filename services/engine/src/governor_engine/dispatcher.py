"""The engine's phase dispatcher over the agent-worker's HTTPS phase-run API.

Ported from GOVERNOR's ``orchestration/governor.py``, which ran the
specialist in process: the engine now sends the visit's ``PhaseSpec`` to
the worker and reads its events (:mod:`governor_core.phase_runs`, the
wire format the agent-worker serves).
Tool-call events go to the engine as they arrive, for the bus and for
``on_phase_end``; they are the worker's word, so they steer quality but
prove nothing (architecture principle 6).

When the engine cancels a dispatch (the visit's deadline passed, or the
run was cancelled), or the event stream fails, the dispatcher sends
``DELETE /phase-runs/{id}`` and waits for the worker to confirm the visit
has stopped before the cancellation or error goes on. A ``failed`` event
also cancels, which is harmless: the worker treats cancelling a finished
run as a no-op.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator

import httpx2
from pydantic import ValidationError

from governor_core.engine.dispatch import DispatchError, EventCallback
from governor_core.events import Origin, ToolCalled
from governor_core.phase_runs import (
    PHASE_RUN_EVENT,
    PhaseRunAccepted,
    PhaseRunCancelled,
    PhaseRunEnded,
    PhaseRunFailed,
)
from governor_core.ports.runtime import PhaseOutcome, PhaseSpec

__all__ = ["HttpPhaseDispatcher", "ServerSentEvent", "read_events"]

_log = logging.getLogger(__name__)

PHASE_RUNS_PATH = "/phase-runs"
_RUN_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


class ServerSentEvent:
    __slots__ = ("data", "event")

    def __init__(self, event: str, data: str) -> None:
        self.event = event
        self.data = data


async def read_events(lines: AsyncIterator[str]) -> AsyncIterator[ServerSentEvent]:
    """Parse a server-sent event stream: ``event:`` and ``data:`` fields, blank-line framed."""
    event = "message"
    data: list[str] = []
    async for raw in lines:
        line = raw.rstrip("\r")
        if not line:
            if data:
                yield ServerSentEvent(event, "\n".join(data))
            event, data = "message", []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "event":
            event = value
        elif name == "data":
            data.append(value)
    if data:
        yield ServerSentEvent(event, "\n".join(data))


class HttpPhaseDispatcher:
    """Runs visits on the agent-worker at ``client``'s base URL.

    The client is the composition root's (TLS settings, timeouts); the
    event stream is read without a read timeout, since the visit's own
    deadline bounds it.
    """

    def __init__(self, client: httpx2.AsyncClient, *, cancel_timeout: float = 60.0) -> None:
        self._client = client
        self._cancel_timeout = cancel_timeout

    async def dispatch(self, spec: PhaseSpec, on_event: EventCallback) -> PhaseOutcome:
        run_id = await self._create(spec)
        try:
            return await self._follow(spec, run_id, on_event)
        except BaseException:
            # Cancelled, or the stream broke: either way the worker's run must
            # stop before the engine closes the visit (the visit fence).
            await asyncio.shield(self._cancel(run_id))
            raise

    async def _create(self, spec: PhaseSpec) -> str:
        try:
            response = await self._client.post(
                PHASE_RUNS_PATH,
                content=spec.to_wire(),
                headers={"Content-Type": "application/json"},
            )
        except httpx2.HTTPError as exc:
            raise DispatchError(f"the worker is unreachable: {exc}") from exc
        if response.status_code != 201:
            raise DispatchError(
                f"the worker refused the phase run: HTTP {response.status_code} "
                f"{response.text[:300]}"
            )
        try:
            run_id = PhaseRunAccepted.model_validate_json(response.content).id
        except ValidationError as exc:
            raise DispatchError("the worker's phase-run reply has no valid id") from exc
        # The id goes into URL paths, so it must not carry path syntax.
        if not _RUN_ID.match(run_id):
            raise DispatchError("the worker's phase-run id is not a plain name")
        return run_id

    async def _follow(self, spec: PhaseSpec, run_id: str, on_event: EventCallback) -> PhaseOutcome:
        url = f"{PHASE_RUNS_PATH}/{run_id}/events"
        try:
            async with self._client.stream(
                "GET", url, headers={"Accept": "text/event-stream"}, timeout=None
            ) as response:
                if response.status_code != 200:
                    raise DispatchError(
                        f"the worker's event stream answered {response.status_code}"
                    )
                async for event in read_events(response.aiter_lines()):
                    outcome = self._handle(spec, event, on_event)
                    if outcome is not None:
                        return outcome
        except httpx2.HTTPError as exc:
            raise DispatchError(f"the worker's event stream failed: {exc}") from exc
        raise DispatchError("the worker's event stream ended without an outcome")

    def _handle(
        self, spec: PhaseSpec, event: ServerSentEvent, on_event: EventCallback
    ) -> PhaseOutcome | None:
        try:
            parsed = PHASE_RUN_EVENT.validate_json(event.data)
        except ValidationError as exc:
            raise DispatchError(f"the worker sent a malformed {event.event!r} event") from exc
        match parsed:
            case ToolCalled():
                if parsed.origin is not Origin.WORKER:
                    raise DispatchError("a worker event must have origin 'worker'")
                on_event(parsed)
                return None
            case PhaseRunEnded():
                return parsed.outcome
            case PhaseRunFailed():
                raise DispatchError(f"the worker failed the visit: {parsed.error}")
            case PhaseRunCancelled():
                raise DispatchError("the worker cancelled the visit")

    async def _cancel(self, run_id: str) -> None:
        try:
            response = await self._client.delete(
                f"{PHASE_RUNS_PATH}/{run_id}", timeout=self._cancel_timeout
            )
        except httpx2.HTTPError:
            _log.exception("Could not cancel phase run %s on the worker", run_id)
            return
        if response.status_code not in (200, 204, 404):
            _log.error("The worker answered %d to cancelling %s", response.status_code, run_id)
