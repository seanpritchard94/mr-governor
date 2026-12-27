"""Placeholder server: answers GET /healthz and nothing else. Replace it with the service."""

from __future__ import annotations

import os
import signal
import socketserver
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import FrameType

HEALTH_PATH = "/healthz"


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != HEALTH_PATH:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = b"ok\n"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        # Health probes arrive every few seconds: keep them out of the access
        # log. A malformed request is answered before it has a path.
        if getattr(self, "path", None) != HEALTH_PATH:
            super().log_request(code, size)


class HealthServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        # HTTPServer.server_bind also looks up the host's fully qualified name,
        # which can block for many seconds where reverse DNS is slow. The name
        # is not used, so bind without it.
        socketserver.TCPServer.server_bind(self)
        host, port = self.socket.getsockname()[:2]
        self.server_name = host
        self.server_port = port


def make_server(host: str, port: int) -> HealthServer:
    return HealthServer((host, port), HealthHandler)


def _stop(signum: int, frame: FrameType | None) -> None:
    # The container runtime sends SIGTERM to stop the service. Python ignores
    # it by default when running as PID 1, so exit cleanly instead.
    raise SystemExit(0)


def serve() -> None:
    host = os.environ.get("HOST", "0.0.0.0")  # noqa: S104 (a container listens on all interfaces)
    port = int(os.environ.get("PORT", "8080"))
    signal.signal(signal.SIGTERM, _stop)
    with make_server(host, port) as server:
        server.serve_forever()
