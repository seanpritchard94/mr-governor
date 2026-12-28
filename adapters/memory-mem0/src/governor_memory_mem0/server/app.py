"""The server's ASGI app: ``POST /memories``, ``POST /search``, ``POST /memories/filter``
and ``GET /healthz``.

Each request is validated against :mod:`governor_memory_mem0.wire` (unknown
fields refused, ``infer`` must be false) and handed to Mem0. Mem0's calls run
one at a time: Qdrant's local mode is one process's files, and Mem0 runs
its store calls on worker threads. A request Mem0 rejects as invalid (its
``ValueError``) is a 400; any other failure is a 500 with the reason kept in
the server's log.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from pydantic import BaseModel, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from governor_memory_mem0.wire import (
    ADD_PATH,
    FILTER_PATH,
    HEALTH_PATH,
    SEARCH_PATH,
    AddRequest,
    AddResponse,
    FilterRequest,
    SearchRequest,
    SearchResponse,
)

__all__ = ["build_app"]

_log = logging.getLogger("governor_memory_mem0.server")


def build_app(memory: Any) -> Starlette:  # Any: Mem0's untyped AsyncMemory
    lock = asyncio.Lock()

    async def add(request: Request) -> Response:
        body = await _parse(request, AddRequest)
        if isinstance(body, Response):
            return body
        [message] = body.messages
        async with lock:
            try:
                result = await memory.add(
                    [message.model_dump()],
                    user_id=body.user_id,
                    metadata=body.metadata,
                    infer=False,
                )
            except ValueError as exc:
                return _error(400, str(exc))
            except Exception:
                _log.exception("Mem0 failed to add a memory")
                return _error(500, "Mem0 failed to add the memory")
        return _reply(AddResponse, result)

    async def search(request: Request) -> Response:
        body = await _parse(request, SearchRequest)
        if isinstance(body, Response):
            return body
        async with lock:
            try:
                result = await memory.search(
                    body.query,
                    filters=dict(body.filters),
                    top_k=body.top_k,
                    threshold=body.threshold,
                )
            except ValueError as exc:
                return _error(400, str(exc))
            except Exception:
                _log.exception("Mem0 failed to search")
                return _error(500, "Mem0 failed to search")
        return _reply(SearchResponse, result)

    async def filtered(request: Request) -> Response:
        body = await _parse(request, FilterRequest)
        if isinstance(body, Response):
            return body
        async with lock:
            try:
                result = await memory.get_all(filters=dict(body.filters), top_k=body.top_k)
            except ValueError as exc:
                return _error(400, str(exc))
            except Exception:
                _log.exception("Mem0 failed to list memories")
                return _error(500, "Mem0 failed to list memories")
        return _reply(SearchResponse, result)

    async def health(request: Request) -> Response:
        return JSONResponse({"status": "ok"})

    return Starlette(
        routes=[
            Route(ADD_PATH, add, methods=["POST"]),
            Route(SEARCH_PATH, search, methods=["POST"]),
            Route(FILTER_PATH, filtered, methods=["POST"]),
            Route(HEALTH_PATH, health, methods=["GET"]),
        ]
    )


async def _parse[M: BaseModel](request: Request, model: type[M]) -> M | Response:
    try:
        return model.model_validate_json(await request.body())
    except ValidationError as exc:
        # Without the input: for a body that is not JSON it is the raw bytes.
        return _error(
            400, exc.errors(include_url=False, include_context=False, include_input=False)
        )


def _reply(model: type[BaseModel], result: object) -> Response:
    """Mem0's answer, checked against the shape the adapter reads, then sent as Mem0 gave it."""
    try:
        model.model_validate(result)
    except ValidationError:
        _log.exception("Mem0 answered in an unexpected shape")
        return _error(500, "Mem0 answered in an unexpected shape")
    return JSONResponse(result)


def _error(status: int, detail: object) -> Response:
    return JSONResponse({"detail": detail}, status_code=status)
