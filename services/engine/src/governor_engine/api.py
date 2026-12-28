"""The engine's run API (plan 1.4): submit, status, cancel and an event stream.

- ``GET /healthz``: liveness for the container's health check.
- ``POST /runs``: submit a run (:class:`~governor_engine.runs.SubmitRequest`).
  ``201`` with the run's view; ``409`` while another run is active;
  ``422`` for an invalid body; ``503`` when no domain is configured.
- ``GET /runs/{run_id}``: the run's status, and its result once finished.
- ``DELETE /runs/{run_id}``: cancel; ``202`` with the run's view.
- ``GET /runs/{run_id}/events``: server-sent events, one per domain event
  (``event`` is its ``kind``), from the start of the run until it finished.
- ``GET /runs/{run_id}/files/{tree}``: the names in the run's ``records``
  (audit log, phase records, summary) or ``artifacts`` (submission files,
  out-of-fold predictions) tree, read from the run store, so ``mrg-cli`` can
  fetch a run's results (plan 1.7). ``GET /runs/{run_id}/files/{tree}/{name}``
  returns one entry's bytes. Checkpoints are never served. ``400`` for a bad
  run id, tree or name; ``404`` for a missing entry.

Served over HTTPS when the settings name a certificate (architecture 9).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from pydantic import TypeAdapter, ValidationError
from sse_starlette import EventSourceResponse, ServerSentEvent
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from governor_core.ports.run_store import EntryNotFoundError, RunStoreError, StoreTree
from governor_core.types.ids import RunId
from governor_engine.runs import (
    SHARED_TREES,
    RunBusyError,
    RunManager,
    SubmitRequest,
    UnknownRunError,
)

__all__ = ["build_app"]

_RUN_ID: TypeAdapter[str] = TypeAdapter(RunId)


def _json(model_json: str, status: int = 200) -> Response:
    return Response(model_json, status_code=status, media_type="application/json")


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def build_app(
    manager: RunManager | None,
    *,
    unavailable: str = "",
    on_shutdown: Callable[[], Awaitable[None]] | None = None,
) -> Starlette:
    """The API over ``manager``; ``None`` serves only health and answers 503 elsewhere."""

    async def healthz(request: Request) -> Response:
        return PlainTextResponse("ok\n")

    def _manager() -> RunManager:
        if manager is None:
            raise _Unavailable
        return manager

    async def submit(request: Request) -> Response:
        try:
            runs = _manager()
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        try:
            body = SubmitRequest.model_validate_json(await request.body() or b"{}")
        except ValidationError as exc:
            return JSONResponse(
                {
                    "error": "invalid run request",
                    "detail": exc.errors(include_url=False, include_context=False),
                },
                status_code=422,
            )
        try:
            view = await runs.submit(body)
        except RunBusyError as exc:
            return _error(409, str(exc))
        return _json(view.model_dump_json(), 201)

    async def status(request: Request) -> Response:
        try:
            view = _manager().view(request.path_params["run_id"])
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        except UnknownRunError:
            return _error(404, "no such run")
        return _json(view.model_dump_json())

    async def cancel(request: Request) -> Response:
        try:
            view = _manager().cancel(request.path_params["run_id"])
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        except UnknownRunError:
            return _error(404, "no such run")
        return _json(view.model_dump_json(), 202)

    async def events(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        try:
            runs = _manager()
            runs.view(run_id)
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        except UnknownRunError:
            return _error(404, "no such run")

        async def stream() -> AsyncIterator[ServerSentEvent]:
            async for event in runs.events(run_id):
                kind = getattr(event, "kind", "event")
                yield ServerSentEvent(data=event.model_dump_json(), event=str(kind))

        return EventSourceResponse(stream())

    def _file_args(request: Request) -> tuple[str, StoreTree] | Response:
        try:
            run_id = _RUN_ID.validate_python(request.path_params["run_id"])
            tree = StoreTree(request.path_params["tree"])
        except ValidationError, ValueError:
            return _error(400, "no such run id or tree")
        if tree not in SHARED_TREES:
            return _error(400, f"the {tree.value} tree is not served")
        return run_id, tree

    async def list_files(request: Request) -> Response:
        try:
            runs = _manager()
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        args = _file_args(request)
        if isinstance(args, Response):
            return args
        try:
            names = await runs.files(*args)
        except RunStoreError as exc:
            return _error(500, f"the run store could not list the run: {exc}")
        return JSONResponse({"run_id": args[0], "tree": args[1].value, "names": list(names)})

    async def read_file(request: Request) -> Response:
        try:
            runs = _manager()
        except _Unavailable:
            return _error(503, unavailable or "the engine has no domain configured")
        args = _file_args(request)
        if isinstance(args, Response):
            return args
        try:
            data = await runs.read_file(*args, request.path_params["name"])
        except ValidationError:
            return _error(400, "not an entry name")
        except EntryNotFoundError:
            return _error(404, "no such entry")
        except RunStoreError as exc:
            return _error(500, f"the run store could not read the entry: {exc}")
        return Response(data, media_type="application/octet-stream")

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if on_shutdown is not None:
                await on_shutdown()

    return Starlette(
        lifespan=lifespan,
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            Route("/runs", submit, methods=["POST"]),
            Route("/runs/{run_id}", status, methods=["GET"]),
            Route("/runs/{run_id}", cancel, methods=["DELETE"]),
            Route("/runs/{run_id}/events", events, methods=["GET"]),
            Route("/runs/{run_id}/files/{tree}", list_files, methods=["GET"]),
            Route("/runs/{run_id}/files/{tree}/{name:path}", read_file, methods=["GET"]),
        ],
    )


class _Unavailable(Exception):
    pass
