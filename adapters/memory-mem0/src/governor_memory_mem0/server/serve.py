"""The infra/mem0 image's entrypoint: ``python -m governor_memory_mem0.server``."""

from __future__ import annotations

import logging

import uvicorn

from governor_memory_mem0.server.app import build_app
from governor_memory_mem0.server.memory import build_memory
from governor_memory_mem0.server.settings import Mem0ServerSettings

__all__ = ["serve"]


def serve() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = Mem0ServerSettings()
    app = build_app(build_memory(settings))
    tls = settings.tls
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        ssl_certfile=tls.certfile if tls else None,
        ssl_keyfile=tls.keyfile if tls else None,
        log_level="info",
    )
