"""The phase-run API (architecture 7.7, plan 1.5; wire shapes in ``governor_core.phase_runs``).

- ``POST /phase-runs``: body is a ``PhaseSpec`` (``PhaseSpec.to_wire``).
  Starts the visit and answers 201 with a ``PhaseRunAccepted``.
- ``GET /phase-runs/{id}/events``: server-sent events, from the visit's first
  event, ending after its terminal event.
- ``GET /phase-runs/{id}``: a ``PhaseRunStatus``.
- ``DELETE /phase-runs/{id}``: cancels the visit; answers with its status.
- ``GET /healthz``: liveness for the container's health check.

The worker is stateless between visits: it keeps a finished visit only so
the engine can read its events and status, and forgets the oldest past
``keep``. A visit's token is never logged or echoed.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from pydantic import ValidationError
from sse_starlette import EventSourceResponse, ServerSentEvent
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from governor_core.events import EventBus, ToolCalled
from governor_core.hooks import PhaseHooks
from governor_core.phase_runs import (
    PhaseRunAccepted,
    PhaseRunCancelled,
    PhaseRunEnded,
    PhaseRunEvent,
    PhaseRunFailed,
    PhaseRunState,
    PhaseRunStatus,
)
from governor_core.ports.monitor import Monitor, NoopMonitor
from governor_core.ports.runtime import AgentRuntime, PhaseOutcome, PhaseSpec

__all__ = [
    "CatalogMismatchError",
    "HooksFactory",
    "PhaseRunService",
    "RuntimeFactory",
    "SpecRefusedError",
    "UnknownPhaseError",
    "create_app",
]

_log = logging.getLogger(__name__)

type RuntimeFactory = Callable[[EventBus, PhaseSpec], AgentRuntime]
"""Builds the runtime for one visit (its spec), publishing to that visit's bus."""

type HooksFactory = Callable[[PhaseSpec], PhaseHooks]
"""Builds a fresh gate chain for one visit."""


class SpecRefusedError(ValueError):
    """The worker cannot run this spec as it is (HTTP 422)."""


class UnknownPhaseError(SpecRefusedError):
    """The spec names a phase the worker's domain does not declare."""


class CatalogMismatchError(SpecRefusedError):
    """The engine priced the visit from another model catalog than the worker's (plan 3.3)."""


@dataclass(slots=True)
class _Run:
    id: str
    spec: PhaseSpec
    events: list[PhaseRunEvent] = field(default_factory=list)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    state: PhaseRunState = PhaseRunState.RUNNING
    outcome: PhaseOutcome | None = None
    error: str | None = None
    task: asyncio.Task[None] | None = None

    def add(self, event: PhaseRunEvent) -> None:
        self.events.append(event)
        self.changed.set()
        self.changed = asyncio.Event()

    def end(self, event: PhaseRunEnded | PhaseRunFailed | PhaseRunCancelled) -> None:
        if self.state is not PhaseRunState.RUNNING:
            return
        if isinstance(event, PhaseRunEnded):
            self.state, self.outcome = PhaseRunState.ENDED, event.outcome
        elif isinstance(event, PhaseRunFailed):
            self.state, self.error = PhaseRunState.FAILED, event.error
        else:
            self.state = PhaseRunState.CANCELLED
        self.add(event)

    def status(self) -> PhaseRunStatus:
        return PhaseRunStatus(id=self.id, state=self.state, outcome=self.outcome, error=self.error)


class PhaseRunService:
    """Starts, tracks and cancels phase runs."""

    def __init__(
        self,
        runtime: RuntimeFactory,
        hooks: HooksFactory,
        *,
        keep: int = 100,
        monitor: Monitor | None = None,
    ) -> None:
        self._runtime = runtime
        self._hooks = hooks
        self._keep = keep
        self._monitor: Monitor = monitor or NoopMonitor()
        self._runs: OrderedDict[str, _Run] = OrderedDict()

    def start(self, spec: PhaseSpec) -> _Run:
        for run in self._runs.values():
            same_visit = run.spec.run_id == spec.run_id and run.spec.visit == spec.visit
            if same_visit and run.state is PhaseRunState.RUNNING:
                raise ValueError(f"visit {spec.visit} of run {spec.run_id} is already running")
        hooks = self._hooks(spec)
        run = _Run(id=uuid.uuid4().hex, spec=spec)
        bus = EventBus()
        bus.subscribe(ToolCalled, run.add)
        runtime = self._runtime(bus, spec)
        self._runs[run.id] = run
        run.task = asyncio.create_task(self._drive(run, runtime, hooks), name=f"phase-run-{run.id}")
        self._forget_old()
        return run

    def get(self, run_id: str) -> _Run | None:
        return self._runs.get(run_id)

    async def cancel(self, run: _Run) -> None:
        task = run.task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        run.end(PhaseRunCancelled())

    async def shutdown(self) -> None:
        for run in list(self._runs.values()):
            if run.state is PhaseRunState.RUNNING:
                await self.cancel(run)

    async def _drive(self, run: _Run, runtime: AgentRuntime, hooks: PhaseHooks) -> None:
        spec = run.spec
        try:
            # The visit continues the engine's phase span (plan 3.4), so its
            # model, tool and HTTP spans nest under it in the engine's trace.
            # The context is this task's own: concurrent visits never share it.
            with self._monitor.attach(spec.span_context):
                outcome = await runtime.run_phase(spec, hooks)
        except asyncio.CancelledError:
            run.end(PhaseRunCancelled())
            raise
        except Exception as exc:
            _log.warning(
                "Phase run %s (run %s, phase %s, visit %d) failed: %s",
                run.id,
                spec.run_id,
                spec.phase,
                spec.visit,
                exc,
            )
            run.end(PhaseRunFailed(error=f"{type(exc).__name__}: {exc}"))
            return
        run.end(PhaseRunEnded(outcome=outcome))

    def _forget_old(self) -> None:
        finished = [k for k, r in self._runs.items() if r.state is not PhaseRunState.RUNNING]
        for key in finished[: max(len(finished) - self._keep, 0)]:
            del self._runs[key]

    async def stream(self, run: _Run) -> AsyncIterator[ServerSentEvent]:
        sent = 0
        while True:
            waiter = run.changed
            while sent < len(run.events):
                event = run.events[sent]
                sent += 1
                yield ServerSentEvent(data=event.model_dump_json(), event=event.kind)
            if run.state is not PhaseRunState.RUNNING:
                return
            await waiter.wait()


def create_app(
    service: PhaseRunService, *, on_shutdown: Callable[[], None] | None = None
) -> Starlette:
    async def healthz(request: Request) -> Response:
        return PlainTextResponse("ok\n")

    async def start(request: Request) -> Response:
        try:
            spec = PhaseSpec.model_validate_json(await request.body())
        except ValidationError as exc:
            # The errors name fields and types, never input values, so no token leaks.
            detail = exc.errors(include_input=False, include_url=False)
            return JSONResponse({"error": "invalid phase spec", "detail": detail}, status_code=422)
        try:
            run = service.start(spec)
        except SpecRefusedError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        accepted = PhaseRunAccepted(id=run.id, events=f"/phase-runs/{run.id}/events")
        return Response(
            accepted.model_dump_json(),
            status_code=201,
            media_type="application/json",
            headers={"location": f"/phase-runs/{run.id}"},
        )

    def _found(request: Request) -> _Run | None:
        return service.get(str(request.path_params["run_id"]))

    async def status(request: Request) -> Response:
        run = _found(request)
        if run is None:
            return JSONResponse({"error": "no such phase run"}, status_code=404)
        return Response(run.status().model_dump_json(), media_type="application/json")

    async def events(request: Request) -> Response:
        run = _found(request)
        if run is None:
            return JSONResponse({"error": "no such phase run"}, status_code=404)
        return EventSourceResponse(service.stream(run), ping=15)

    async def cancel(request: Request) -> Response:
        run = _found(request)
        if run is None:
            return JSONResponse({"error": "no such phase run"}, status_code=404)
        await service.cancel(run)
        return Response(run.status().model_dump_json(), media_type="application/json")

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            try:
                await service.shutdown()
            finally:
                if on_shutdown is not None:
                    on_shutdown()

    return Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            Route("/phase-runs", start, methods=["POST"]),
            Route("/phase-runs/{run_id}", status, methods=["GET"]),
            Route("/phase-runs/{run_id}", cancel, methods=["DELETE"]),
            Route("/phase-runs/{run_id}/events", events, methods=["GET"]),
        ],
        lifespan=lifespan,
    )
