"""The container's health probe: ``GET /healthz`` on the loopback, over HTTPS when TLS is set.

The probe ignores proxy settings and does not verify the certificate: it
checks that this process answers, not who it is.
"""

from __future__ import annotations

import os
import ssl
import sys
import urllib.request


def main() -> int:
    port = os.environ.get("GOVERNOR_PORT") or os.environ.get("PORT", "8080")
    tls = any(k.upper().startswith("GOVERNOR_TLS") for k in os.environ)
    scheme = "https" if tls else "http"
    handlers: list[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
    if tls:
        handlers.append(urllib.request.HTTPSHandler(context=ssl._create_unverified_context()))
    try:
        urllib.request.build_opener(*handlers).open(
            f"{scheme}://127.0.0.1:{port}/healthz", timeout=3
        )
    except OSError as exc:
        print(f"unhealthy: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
