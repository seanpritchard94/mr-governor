"""The Phoenix container's health probe: GET /healthz on its own port.

Phoenix's image has no shell or curl, so the probe is this stdlib script run
by the image's Python. Over TLS it skips certificate verification: it talks
to its own loopback, where verifying the server's name proves nothing, and
the clients' verification against the development CA is what matters.
"""

import os
import ssl
import sys
import urllib.request

tls = os.environ.get("PHOENIX_TLS_ENABLED", "false").lower() == "true"
port = os.environ.get("PHOENIX_PORT", "6006")
url = f"{'https' if tls else 'http'}://127.0.0.1:{port}/healthz"
context = ssl._create_unverified_context() if tls else None  # noqa: S323  # loopback probe, see above
# The probe must not go through a proxy the environment may name.
opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context)
)
try:
    with opener.open(url, timeout=3) as response:
        sys.exit(0 if response.status == 200 else 1)
except OSError:
    sys.exit(1)
