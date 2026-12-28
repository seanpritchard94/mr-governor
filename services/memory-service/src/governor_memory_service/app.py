"""memory-service's ASGI app: the MCP endpoint behind a token check, and ``/healthz``.

Every request to the MCP endpoint must carry a bearer token that verifies
(:mod:`governor_memory_service.auth`); without one it is answered ``401``
before any MCP handling, as the gateway answers a bad token. Each
``tools/call`` is verified again from its own request's header, by
:class:`~governor_memory_service.tools.MemoryTools`, which also reads the
scope from that token. Listing tools needs a valid token but no scope, so
the engine's catalog token can list them (architecture 7.2).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import mcp_types as types
from mcp.server import Server
from mcp.server.context import ServerRequestContext
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from governor_memory_service.auth import TokenError, TokenVerifier, bearer_token
from governor_memory_service.background import BackgroundTask
from governor_memory_service.tools import MemoryTools

__all__ = ["HEALTH_PATH", "SERVER_NAME", "TokenGate", "build_app", "build_server"]

HEALTH_PATH = "/healthz"
SERVER_NAME = "memory"


def build_server(tools: MemoryTools, *, version: str = "") -> Server[Any]:
    """The MCP server: lists the two tools and hands each call its request's token."""

    async def list_tools(
        ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools.listing())

    async def call_tool(
        ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        request = ctx.request
        header = request.headers.get("authorization") if isinstance(request, Request) else None
        return await tools.call(params.name, params.arguments or {}, authorization=header)

    return Server(SERVER_NAME, version=version, on_list_tools=list_tools, on_call_tool=call_tool)


class TokenGate:
    """ASGI middleware: the MCP path answers ``401`` to a request without a valid token."""

    def __init__(self, app: ASGIApp, *, verifier: TokenVerifier, path: str) -> None:
        self._app = app
        self._verifier = verifier
        self._path = path.rstrip("/")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].rstrip("/") == self._path:
            request = Request(scope)
            try:
                await self._verifier.verify(bearer_token(request.headers.get("authorization")))
            except TokenError:
                # The reason stays in the service; the caller learns only that it failed.
                response = JSONResponse(
                    {"error": "authentication failed"},
                    status_code=401,
                    headers={"www-authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return
        await self._app(scope, receive, send)


def build_app(
    tools: MemoryTools,
    *,
    verifier: TokenVerifier,
    mcp_path: str = "/mcp",
    version: str = "",
    background: Callable[[], Awaitable[object]] | None = None,
    on_shutdown: Callable[[], Awaitable[None]] | None = None,
) -> Starlette:
    """The service's app. The MCP SDK's session manager runs in its lifespan, and
    ``background`` (the one-time memory copy) starts once the app has started.

    ``on_shutdown`` runs when the lifespan ends, after the session manager
    stops (the composition root closes its clients and flushes spans there).
    """

    async def health(request: Request) -> Response:
        return JSONResponse({"status": "ok", "server": SERVER_NAME})

    server = build_server(tools, version=version)
    app = server.streamable_http_app(
        streamable_http_path=mcp_path,
        # Not loopback: the gateway calls the service by its compose name.
        host="0.0.0.0",  # noqa: S104
        custom_starlette_routes=[Route(HEALTH_PATH, health, methods=["GET"])],
    )
    app.add_middleware(TokenGate, verifier=verifier, path=mcp_path)
    if background is not None:
        app.add_middleware(BackgroundTask, start=background)
    if on_shutdown is not None:
        inner = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(started: Starlette) -> AsyncIterator[Any]:
            try:
                async with inner(started) as state:
                    yield state
            finally:
                await on_shutdown()

        app.router.lifespan_context = lifespan
    return app
