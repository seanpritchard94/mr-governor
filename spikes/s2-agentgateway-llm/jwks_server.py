"""Serve the spike's JWKS over HTTPS, standing in for the engine's JWKS endpoint (throwaway)."""

from __future__ import annotations

import http.server
import ssl
from pathlib import Path

ROOT = Path("/jwks")
CERTS = Path("/certs")


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/jwks.json":
            self.send_error(404)
            return
        body = (ROOT / "jwks.json").read_bytes()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("cache-control", "max-age=60")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(CERTS / "jwks.pem", CERTS / "jwks-key.pem")
server = http.server.HTTPServer(("0.0.0.0", 8443), Handler)  # noqa: S104 (in a container)
server.socket = ctx.wrap_socket(server.socket, server_side=True)
server.serve_forever()
