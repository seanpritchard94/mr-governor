"""The container health probe: ``python -m governor_mcp_kit.healthcheck``.

It reads the same ``MRG_MCP_*`` settings as the server, so it speaks HTTPS
when the server does (review queue, 0.1 item 9). It calls ``/healthz`` on the
loopback address, trusting ``tls_ca_file`` when it is set. Without a CA file
it still encrypts but skips certificate verification: the probe talks to its
own container, and checks liveness, not identity. Proxy settings are
ignored. It exits 0 when the server answers 200, and 1 otherwise.
"""

from __future__ import annotations

import ssl
import sys
import urllib.error
import urllib.request

from pydantic import ValidationError

from governor_mcp_kit.http import HEALTH_PATH, ServeSettings

__all__ = ["main", "probe"]


def _context(settings: ServeSettings) -> ssl.SSLContext | None:
    if settings.insecure_plaintext:
        return None
    if settings.tls_ca_file is not None:
        context = ssl.create_default_context(cafile=str(settings.tls_ca_file))
        # The certificate names the service, not the loopback address.
        context.check_hostname = False
        return context
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def probe(settings: ServeSettings, *, host: str = "127.0.0.1", timeout: float = 5.0) -> bool:
    """Whether the server at ``host`` answers its health endpoint with 200."""
    url = f"{settings.scheme}://{host}:{settings.port}{HEALTH_PATH}"
    handlers: list[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
    context = _context(settings)
    if context is not None:
        handlers.append(urllib.request.HTTPSHandler(context=context))
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(url, timeout=timeout) as response:
            return int(response.status) == 200
    except urllib.error.URLError, OSError:
        return False


def main() -> int:
    try:
        settings = ServeSettings()
    except ValidationError as exc:
        print(f"healthcheck: bad settings: {exc}", file=sys.stderr)
        return 1
    return 0 if probe(settings) else 1


if __name__ == "__main__":
    raise SystemExit(main())
