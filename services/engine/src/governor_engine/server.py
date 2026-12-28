"""Serve the engine with uvicorn, over HTTPS when the settings name a certificate."""

from __future__ import annotations

import logging

import uvicorn

from governor_engine.wiring import EngineService, build

__all__ = ["serve", "uvicorn_config"]


def uvicorn_config(service: EngineService) -> uvicorn.Config:
    settings = service.settings
    tls = settings.tls
    return uvicorn.Config(
        service.served(),
        host=settings.host,
        port=settings.port,
        ssl_certfile=tls.certfile if tls is not None else None,
        ssl_keyfile=tls.keyfile if tls is not None else None,
        # Health probes arrive every few seconds; keep the access log for runs.
        access_log=False,
        lifespan="on",
    )


def serve() -> None:
    # The engine's own lines at INFO (run progress, the gateway's streamed
    # access log); every other library at WARNING.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("governor_engine").setLevel(logging.INFO)
    # uvicorn handles SIGTERM, which the container runtime sends to stop the service.
    uvicorn.Server(uvicorn_config(build())).run()
