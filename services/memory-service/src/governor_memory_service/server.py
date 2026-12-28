"""memory-service's entrypoint: compose, then serve over HTTPS (HTTP without TLS settings)."""

from __future__ import annotations

import logging

import uvicorn

from governor_core.composition import compose
from governor_memory_service.settings import MemoryServiceSettings
from governor_memory_service.wiring import wire

__all__ = ["serve"]

_log = logging.getLogger("governor_memory_service")


def serve() -> None:
    logging.basicConfig(level=logging.INFO)
    app, report = compose(MemoryServiceSettings, lambda s, a: (wire(s, a), s))
    starlette_app, settings = app
    for degraded in report.degraded:
        _log.warning("Port %s runs degraded: %s", degraded.port, degraded.error)
    tls = settings.tls
    # uvicorn handles SIGTERM itself and exits 0 after a graceful shutdown.
    uvicorn.run(
        starlette_app,
        host=settings.host,
        port=settings.port,
        ssl_certfile=tls.certfile if tls else None,
        ssl_keyfile=tls.keyfile if tls else None,
        log_level="info",
    )
