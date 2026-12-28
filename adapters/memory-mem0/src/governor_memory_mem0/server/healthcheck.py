"""The container's health probe: ``python -m governor_memory_mem0.server.healthcheck``.

GETs ``/healthz`` on the service's own loopback, over HTTPS when TLS is
configured (the certificate names the service, not the loopback, so the
probe does not verify it) and plain HTTP otherwise. It ignores proxy
settings. Exit 0 when healthy.
"""

from __future__ import annotations

import os
import ssl
import sys
import urllib.request


def main() -> int:
    port = os.environ.get("GOVERNOR_PORT", "8443")
    tls = bool(
        os.environ.get("GOVERNOR_TLS__CERTFILE") or os.environ.get("GOVERNOR_TLS")
    )  # nested or JSON
    scheme = "https" if tls else "http"
    handlers: list[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
    if tls:
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE  # loopback probe of our own process
        handlers.append(urllib.request.HTTPSHandler(context=context))
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(f"{scheme}://127.0.0.1:{port}/healthz", timeout=3) as response:
            return 0 if response.status == 200 else 1
    except OSError:
        return 1


if __name__ == "__main__":
    sys.exit(main())
