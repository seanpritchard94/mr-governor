"""The fetch container's health check: both processes answer.

The server must answer HTTP on loopback (any status: a GET on /mcp without
a session is refused, which still shows it is up), and Caddy must accept a
TCP connection on 8443. Neither probe sends the key.
"""

import socket
import sys
import urllib.error
import urllib.request

try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    opener.open("http://127.0.0.1:3001/mcp", timeout=3)
except urllib.error.HTTPError:
    pass  # an HTTP answer, so the server is up
except OSError as exc:
    sys.exit(f"fetch server: {exc}")

try:
    socket.create_connection(("127.0.0.1", 8443), timeout=3).close()
except OSError as exc:
    sys.exit(f"caddy: {exc}")
