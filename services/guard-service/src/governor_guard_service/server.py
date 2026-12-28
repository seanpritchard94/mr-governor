"""Serve guard-service: the HTTPS webhook app (uvicorn) and the gRPC MCP hook, in one event loop.

Both listeners use the same certificate when ``tls`` is set. Without it they
serve plain HTTP and plaintext gRPC, for tests on the loopback only: every
hop between containers is HTTPS (CLAUDE.md, Security), so the compose stack
always sets it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path

import grpc
import uvicorn

from governor_guard_service.mcp_hook import ext_mcp_handler
from governor_guard_service.settings import GuardServiceSettings
from governor_guard_service.wiring import GuardServiceRuntime, build

__all__ = ["grpc_server", "serve", "uvicorn_config"]


def uvicorn_config(runtime: GuardServiceRuntime) -> uvicorn.Config:
    settings = runtime.settings
    tls = settings.tls
    return uvicorn.Config(
        runtime.app,
        host=settings.host,
        port=settings.port,
        ssl_certfile=tls.certfile if tls is not None else None,
        ssl_keyfile=tls.keyfile if tls is not None else None,
        access_log=False,
        lifespan="off",
    )


def grpc_server(
    runtime: GuardServiceRuntime, settings: GuardServiceSettings
) -> tuple[grpc.aio.Server, int]:
    """The ExtMcp server, bound (not started); returns it with its port."""
    server = grpc.aio.server()
    server.add_generic_rpc_handlers((ext_mcp_handler(runtime.hook),))
    address = f"{settings.host}:{settings.grpc_port}"
    if settings.tls is not None:
        credentials = grpc.ssl_server_credentials(
            [(Path(settings.tls.keyfile).read_bytes(), Path(settings.tls.certfile).read_bytes())]
        )
        port = server.add_secure_port(address, credentials)
    else:
        port = server.add_insecure_port(address)
    return server, port


async def _serve(runtime: GuardServiceRuntime) -> None:
    hook, _ = grpc_server(runtime, runtime.settings)
    await hook.start()
    try:
        # uvicorn handles SIGTERM, which the container runtime sends to stop
        # the service; the gRPC server stops when it returns.
        await uvicorn.Server(uvicorn_config(runtime)).serve()
    finally:
        await hook.stop(grace=2)
        with contextlib.suppress(Exception):
            runtime.monitor.shutdown()


def serve() -> None:
    # Shadow verdicts are logged at info (``screening``): without this they
    # would never reach the container's log, and shadow mode would record
    # nothing.
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_serve(build()))
