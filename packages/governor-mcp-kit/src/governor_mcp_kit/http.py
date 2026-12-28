"""Serve a kit server over streamable HTTP, with TLS and a health endpoint.

Every hop between containers is HTTPS (architecture section 9), so
:class:`ServeSettings` requires a certificate and key unless plain HTTP is
asked for by name (``MRG_MCP_INSECURE_PLAINTEXT=true``), which only local
tests should do. The app serves:

- ``POST /mcp`` (``mcp_path``): the MCP endpoint, stateful streamable HTTP;
- ``GET /healthz``: 200 ``{"status": "ok"}`` once ``ready()`` is true, else
  503, for the container's health check (:mod:`governor_mcp_kit.healthcheck`).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import uvicorn
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from governor_mcp_kit.server import KitServer

__all__ = ["HEALTH_PATH", "ServeSettings", "build_app", "serve"]

HEALTH_PATH = "/healthz"


class ServeSettings(BaseSettings):
    """How a kit server listens. Read from ``MRG_MCP_*`` environment variables."""

    model_config = SettingsConfigDict(env_prefix="MRG_MCP_", extra="forbid", frozen=True)

    host: str = "0.0.0.0"  # noqa: S104 - a container listens on every interface
    port: int = Field(default=8443, ge=1, le=65535)
    mcp_path: str = Field(default="/mcp", pattern=r"^/[A-Za-z0-9/_-]*$")
    tls_cert_file: Path | None = None
    tls_key_file: Path | None = None
    tls_ca_file: Path | None = None
    """The CA that signed the certificate, which the health probe trusts."""
    insecure_plaintext: bool = False
    """Serve plain HTTP. Only for local tests; never in a container."""
    require_caller: bool = False
    """Refuse a fenced call whose request names no caller (``x-mrg-caller-sub``).

    Set behind a gateway that names every caller (the compose stack, plan
    2.3), so a gateway that lost that setting fails closed rather than
    skipping the visit fence's ``sub`` check.
    """

    @model_validator(mode="after")
    def _tls_or_plaintext(self) -> Self:
        has_cert = self.tls_cert_file is not None and self.tls_key_file is not None
        if (self.tls_cert_file is None) != (self.tls_key_file is None):
            raise ValueError("set both tls_cert_file and tls_key_file, or neither")
        if not has_cert and not self.insecure_plaintext:
            raise ValueError(
                "a kit server serves HTTPS: set tls_cert_file and tls_key_file "
                "(or insecure_plaintext for a local test)"
            )
        if has_cert and self.insecure_plaintext:
            raise ValueError("insecure_plaintext and a TLS certificate cannot both be set")
        return self

    @property
    def scheme(self) -> str:
        return "http" if self.insecure_plaintext else "https"


def build_app(
    kit: KitServer, settings: ServeSettings, *, ready: Callable[[], bool] = lambda: True
) -> Starlette:
    """The ASGI app: the MCP endpoint and the health endpoint.

    It also applies ``settings.require_caller`` to the kit's visit fence.
    """
    kit.fence.require_caller = settings.require_caller

    async def health(request: Request) -> Response:
        if ready():
            return JSONResponse({"status": "ok", "server": kit.name})
        return JSONResponse({"status": "starting", "server": kit.name}, status_code=503)

    return kit.server.streamable_http_app(
        streamable_http_path=settings.mcp_path,
        host=settings.host,
        custom_starlette_routes=[Route(HEALTH_PATH, health, methods=["GET"])],
    )


def uvicorn_config(app: Starlette, settings: ServeSettings) -> uvicorn.Config:
    # Any: uvicorn's options are untyped keyword arguments.
    tls: dict[str, Any] = {}
    if settings.tls_cert_file is not None and settings.tls_key_file is not None:
        tls = {
            "ssl_certfile": str(settings.tls_cert_file),
            "ssl_keyfile": str(settings.tls_key_file),
        }
    return uvicorn.Config(
        app, host=settings.host, port=settings.port, log_config=None, lifespan="on", **tls
    )


async def serve(
    kit: KitServer, settings: ServeSettings, *, ready: Callable[[], bool] = lambda: True
) -> None:
    """Serve ``kit`` until the process is stopped (SIGTERM stops uvicorn cleanly)."""
    await uvicorn.Server(uvicorn_config(build_app(kit, settings, ready=ready), settings)).serve()
