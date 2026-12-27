import socket
import threading
from collections.abc import Iterator
from http.client import HTTPConnection

import pytest

from governor_template_service.server import make_server


@pytest.fixture
def port() -> Iterator[int]:
    server = make_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _get(port: int, path: str) -> tuple[int, bytes]:
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def test_healthz_answers_ok(port: int) -> None:
    assert _get(port, "/healthz") == (200, b"ok\n")


def test_other_paths_are_not_found(port: int) -> None:
    status, _ = _get(port, "/")
    assert status == 404


def test_malformed_request_gets_bad_request(port: int) -> None:
    # A request line that does not parse is answered before it has a path.
    with socket.create_connection(("127.0.0.1", port), timeout=5) as connection:
        connection.sendall(b"GARBAGE\r\n\r\n")
        response = b"".join(iter(lambda: connection.recv(4096), b""))
    assert b"Error code: 400" in response
