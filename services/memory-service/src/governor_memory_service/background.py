"""Work that runs beside the service while it serves: the one-time memory copy (plan 4.5)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from starlette.types import ASGIApp, Message, Receive, Scope, Send

__all__ = ["BackgroundTask"]

_log = logging.getLogger("governor_memory_service")


class BackgroundTask:
    """ASGI middleware: starts ``start()`` once the app has started, and cancels it
    when the app shuts down. A failure is logged; the service keeps serving."""

    def __init__(self, app: ASGIApp, *, start: Callable[[], Awaitable[object]]) -> None:
        self._app = app
        self._start = start

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "lifespan":
            await self._app(scope, receive, send)
            return
        task: asyncio.Task[object] | None = None

        async def run() -> object:
            return await self._start()

        async def watched_send(message: Message) -> None:
            nonlocal task
            if message["type"] == "lifespan.startup.complete":
                task = asyncio.create_task(run())
                task.add_done_callback(_report)
            elif message["type"].startswith("lifespan.shutdown") and task is not None:
                task.cancel()
            await send(message)

        try:
            await self._app(scope, receive, watched_send)
        finally:
            if task is not None:
                task.cancel()


def _report(task: asyncio.Task[object]) -> None:
    if not task.cancelled() and (error := task.exception()) is not None:
        _log.error("background task failed", exc_info=error)
