"""The worker's entrypoint: compose, then serve over HTTPS (HTTP without TLS settings)."""

from __future__ import annotations

import logging

import uvicorn

from governor_agent_worker.settings import AgentWorkerSettings
from governor_agent_worker.wiring import wire
from governor_core.composition import compose

__all__ = ["serve"]

_log = logging.getLogger("governor_agent_worker")


def serve() -> None:
    logging.basicConfig(level=logging.INFO)
    (app, settings), report = compose(AgentWorkerSettings, wire)
    for degraded in report.degraded:
        _log.warning("Port %s runs degraded: %s", degraded.port, degraded.error)
    tls = settings.tls
    # uvicorn handles SIGTERM itself and exits 0 after a graceful shutdown.
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        ssl_certfile=tls.certfile if tls else None,
        ssl_keyfile=tls.keyfile if tls else None,
        log_level="info",
    )
