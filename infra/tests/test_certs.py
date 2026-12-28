"""infra/certs/generate.sh: the compose stack's development CA and certificates (plan 1.7).

Each certificate is checked the way the stack uses it: a TLS handshake that
Python 3.14's default client context accepts (its strict X.509 checks need
the CA's keyUsage and the leaf's key identifiers, review queue 1.6 item 9),
for every name the service is reached by.
"""

from __future__ import annotations

import os
import shutil
import socket
import ssl
import subprocess
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "certs" / "generate.sh"

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl")


def _generate(out: Path, host_ca: Path | None = None) -> str:
    args = ["sh", str(SCRIPT), str(out)] + ([str(host_ca)] if host_ca else [])
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=120).stdout


def _handshake(out: Path, service: str, server_hostname: str) -> None:
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(out / service / "tls.crt", out / service / "tls.key")
    client = ssl.create_default_context(cafile=str(out / "ca" / "ca.crt"))
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            connection, _ = listener.accept()
            with server.wrap_socket(connection, server_side=True) as tls:
                tls.recv(1)
        except (OSError, ssl.SSLError) as exc:
            errors.append(exc)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
            with client.wrap_socket(raw, server_hostname=server_hostname) as tls:
                tls.sendall(b"x")
    finally:
        thread.join(timeout=10)
        listener.close()


@pytest.fixture(scope="module")
def certs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("certs")
    _generate(out / "volume", out / "host")
    return out


@pytest.mark.parametrize(
    ("service", "name"),
    [
        ("engine", "engine"),
        ("engine", "localhost"),
        ("agent-worker", "agent-worker"),
        ("agentgateway", "agentgateway"),
        ("phoenix", "phoenix"),
        ("mock-llm", "mock-llm"),
        ("memory-service", "memory-service"),
        ("mem0", "mem0"),
        # Launched tool servers are verified against one fixed name, whatever the run.
        ("tool-server", "tool-server.mrg.internal"),
    ],
)
def test_each_certificate_passes_a_strict_handshake(certs: Path, service: str, name: str) -> None:
    _handshake(certs / "volume", service, name)


def test_a_certificate_does_not_cover_another_service(certs: Path) -> None:
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(certs / "volume", "mock-llm", "engine")


def test_the_ca_key_stays_private_and_the_ca_is_copied_for_the_host(certs: Path) -> None:
    volume = certs / "volume"
    assert (volume / "private" / "ca.key").stat().st_mode & 0o077 == 0
    assert (volume / "engine" / "tls.key").stat().st_mode & 0o077 == 0
    assert not (volume / "ca" / "ca.key").exists()
    assert (certs / "host" / "ca.crt").read_bytes() == (volume / "ca" / "ca.crt").read_bytes()


def test_a_second_run_keeps_the_ca_and_the_certificates(tmp_path: Path) -> None:
    _generate(tmp_path)
    ca = (tmp_path / "ca" / "ca.crt").read_bytes()
    leaf = (tmp_path / "engine" / "tls.crt").read_bytes()
    output = _generate(tmp_path)
    assert "making" not in output
    assert (tmp_path / "ca" / "ca.crt").read_bytes() == ca
    assert (tmp_path / "engine" / "tls.crt").read_bytes() == leaf


def test_a_missing_certificate_is_made_again_under_the_same_ca(tmp_path: Path) -> None:
    _generate(tmp_path)
    ca = (tmp_path / "ca" / "ca.crt").read_bytes()
    (tmp_path / "engine" / "tls.crt").unlink()
    output = _generate(tmp_path)
    assert "making the certificate for engine" in output
    assert "making the development CA" not in output
    assert (tmp_path / "ca" / "ca.crt").read_bytes() == ca
    _handshake(tmp_path, "engine", "engine")


def test_a_certificate_whose_names_changed_is_made_again(tmp_path: Path) -> None:
    _generate(tmp_path)
    env = {
        **os.environ,
        "MRG_CERT_SERVICES": "engine|10001|DNS:engine,DNS:engine.mrg.internal",
    }
    args = ["sh", str(SCRIPT), str(tmp_path)]
    output = subprocess.run(
        args, check=True, capture_output=True, text=True, timeout=120, env=env
    ).stdout
    assert "making the certificate for engine" in output
    _handshake(tmp_path, "engine", "engine.mrg.internal")
