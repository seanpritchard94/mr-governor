"""The service over HTTPS, as the gateway reaches it: MCP with a forwarded bearer token.

The app is the one the composition root builds, served by uvicorn with a
throwaway CA; the store is the filesystem store and the guard is Presidio,
so what is checked here is what runs in the container. Only the JWKS is
served in process (the engine's, by identity-local).
"""

from __future__ import annotations

import asyncio
import socket
import ssl
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx2
import pytest
import trustme
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from governor_core.composition import compose
from governor_core.errors import ConfigurationError
from governor_guard_presidio import PresidioGuard
from governor_memory_fs import FsMemoryStore
from governor_memory_service.app import build_app
from governor_memory_service.healthcheck import main as healthcheck
from governor_memory_service.settings import MemoryServiceSettings
from governor_memory_service.tools import MemoryTools
from governor_memory_service.wiring import wire
from governor_testkit.guards import AllowingGuard

if TYPE_CHECKING:
    from tests.conftest import Tokens  # the fixture's type only


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def guard() -> PresidioGuard:
    return PresidioGuard()


@pytest.fixture
def ca(tmp_path: Path) -> tuple[trustme.CA, Path, Path]:
    authority = trustme.CA()
    cert = authority.issue_cert("localhost", "127.0.0.1")
    cert.private_key_pem.write_to_path(str(tmp_path / "key.pem"))
    cert.cert_chain_pems[0].write_to_path(str(tmp_path / "cert.pem"))
    return authority, tmp_path / "cert.pem", tmp_path / "key.pem"


@asynccontextmanager
async def serving(app: Any, port: int, cert: Path, key: Path) -> AsyncIterator[str]:
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        ssl_certfile=str(cert),
        ssl_keyfile=str(key),
        log_config=None,
        lifespan="on",
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield f"https://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


def test_the_service_over_https_scopes_redacts_and_stores(
    tokens: Tokens,
    guard: PresidioGuard,
    ca: tuple[trustme.CA, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority, cert, key = ca
    store_root = tmp_path / "memory"
    store_root.mkdir()
    verifier = tokens.verifier()
    tools = MemoryTools(
        store=FsMemoryStore(store_root), guard=guard, classifier=AllowingGuard(), verifier=verifier
    )
    app = build_app(tools, verifier=verifier)
    port = free_port()
    engine, phase = tokens.mint(), tokens.phase()
    other_scope = tokens.phase(mem_scope="example:fp-2")
    catalog = tokens.mint(sub="run-1/catalog", role="catalog", mem_scope=None)

    async def session_call(base: str, token: str, name: str | None, args: dict[str, Any]) -> Any:
        context = ssl.create_default_context()
        authority.configure_trust(context)
        headers = {"authorization": f"Bearer {token}"}
        async with httpx2.AsyncClient(verify=context, headers=headers) as http:
            async with Client(streamable_http_client(f"{base}/mcp", http_client=http)) as client:
                if name is None:
                    return (await client.list_tools()).tools
                return await client.call_tool(name, args)

    async def body() -> None:
        async with serving(app, port, cert, key) as base:
            listed = await session_call(base, catalog, None, {})
            assert {t.name for t in listed} == {"recall_memory", "remember"}

            written = await session_call(
                base,
                engine,
                "remember",
                {
                    "content": "Ask Maria Garcia (maria.garcia@example.com) why age uses '?'.",
                    "kind": "lesson",
                    "evidence": {"phase": "Collect", "note": "call +1 415-555-0132"},
                    "idempotency_key": "run-1/Collect/1",
                },
            )
            assert not written.is_error, written
            assert written.structured_content["redactions"] == 2

            denied = await session_call(
                base,
                phase,
                "remember",
                {"content": "x", "kind": "lesson", "idempotency_key": "run-1/Collect/2"},
            )
            assert denied.structured_content["refusal_code"] == "forbidden"

            recalled = await session_call(base, phase, "recall_memory", {"query": "age"})
            (item,) = recalled.structured_content["items"]
            assert "Maria" not in item["content"] and "example.com" not in item["content"]
            assert "<PERSON>" in item["content"] and "<EMAIL_ADDRESS>" in item["content"]
            assert item["evidence"] == {"phase": "Collect", "note": "call <PHONE_NUMBER>"}

            elsewhere = await session_call(base, other_scope, "recall_memory", {"query": "age"})
            assert elsewhere.structured_content["items"] == []

            # No token, or a bad one: 401 before any MCP handling.
            context = ssl.create_default_context()
            authority.configure_trust(context)
            async with httpx2.AsyncClient(verify=context) as http:
                bare = await http.post(f"{base}/mcp", json={"jsonrpc": "2.0", "id": 1})
                bad = await http.post(
                    f"{base}/mcp",
                    json={"jsonrpc": "2.0", "id": 1},
                    headers={"authorization": "Bearer nope"},
                )
                health = await http.get(f"{base}/healthz")
            assert (bare.status_code, bad.status_code) == (401, 401)
            assert bare.headers["www-authenticate"] == "Bearer"
            assert health.status_code == 200

            monkeypatch.setenv("GOVERNOR_PORT", str(port))
            monkeypatch.setenv("GOVERNOR_TLS__CERTFILE", str(cert))
            assert await asyncio.to_thread(healthcheck) == 0

    asyncio.run(body())
    # What reached the disk: redacted, in the token's scope.
    text = (store_root / "items.jsonl").read_text()
    assert "maria" not in text.casefold() and "555-0132" not in text
    assert '"scope":"example:fp-1"' in text


def test_the_composition_root_wires_the_selected_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "GOVERNOR_STORE", f'{{"adapter": "fs", "options": {{"root": "{tmp_path}"}}}}'
    )
    monkeypatch.setenv(
        "GOVERNOR_TOKENS",
        '{"jwks_url": "https://engine:8443/.well-known/jwks.json", "issuer": "https://engine:8443"}',
    )
    monkeypatch.setenv(
        "GOVERNOR_CLASSIFIER",
        '{"adapter": "guard-service", "options": {"url": "https://guard-service:8443"}}',
    )
    app, report = compose(MemoryServiceSettings, wire)
    assert report.degraded == ()
    assert {r.port for r in report.resolutions} == {"memory", "guard", "monitor"}
    assert app is not None


def test_a_missing_store_root_degrades_to_the_refusing_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing"
    monkeypatch.setenv("GOVERNOR_STORE", f'{{"adapter": "fs", "options": {{"root": "{missing}"}}}}')
    monkeypatch.setenv(
        "GOVERNOR_TOKENS",
        '{"jwks_url": "https://engine:8443/.well-known/jwks.json", "issuer": "https://engine:8443"}',
    )
    monkeypatch.setenv(
        "GOVERNOR_CLASSIFIER",
        '{"adapter": "guard-service", "options": {"url": "https://guard-service:8443"}}',
    )
    _, report = compose(MemoryServiceSettings, wire)
    assert [r.port for r in report.degraded] == ["memory"]


def test_plain_http_jwks_and_unknown_settings_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVERNOR_STORE", '{"adapter": "fs", "options": {"root": "/tmp"}}')
    monkeypatch.setenv("GOVERNOR_TOKENS", '{"jwks_url": "http://engine/jwks", "issuer": "x"}')
    monkeypatch.setenv(
        "GOVERNOR_CLASSIFIER",
        '{"adapter": "guard-service", "options": {"url": "https://guard-service:8443"}}',
    )
    with pytest.raises(ConfigurationError, match="jwks_url"):
        compose(MemoryServiceSettings, wire)
    monkeypatch.setenv("GOVERNOR_STOER", "{}")
    with pytest.raises(ConfigurationError, match="GOVERNOR_STOER"):
        compose(MemoryServiceSettings, wire)


def test_the_composition_root_wires_g5s_classifier_from_guard_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stack's selection (plan 6.5): the ``guard-service`` adapter, found by entry point."""
    monkeypatch.setenv(
        "GOVERNOR_STORE", f'{{"adapter": "fs", "options": {{"root": "{tmp_path}"}}}}'
    )
    monkeypatch.setenv(
        "GOVERNOR_TOKENS",
        '{"jwks_url": "https://engine:8443/.well-known/jwks.json", "issuer": "https://engine:8443"}',
    )
    monkeypatch.setenv(
        "GOVERNOR_CLASSIFIER",
        '{"adapter": "guard-service", "options": {"url": "https://guard-service:8443"}}',
    )
    _, report = compose(MemoryServiceSettings, wire)
    guards = [r for r in report.resolutions if r.port == "guard"]
    assert sorted(r.requested for r in guards) == ["guard-service", "presidio"]
    assert report.degraded == ()
    monkeypatch.setenv(
        "GOVERNOR_CLASSIFIER",
        '{"adapter": "guard-service", "options": {"url": "http://guard-service:8443"}}',
    )
    with pytest.raises(ConfigurationError):
        compose(MemoryServiceSettings, wire)


def test_without_g5s_classifier_the_service_does_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A guard port has no off mode (plan 6.5)."""
    monkeypatch.setenv(
        "GOVERNOR_STORE", f'{{"adapter": "fs", "options": {{"root": "{tmp_path}"}}}}'
    )
    monkeypatch.setenv(
        "GOVERNOR_TOKENS",
        '{"jwks_url": "https://engine:8443/.well-known/jwks.json", "issuer": "https://engine:8443"}',
    )
    monkeypatch.delenv("GOVERNOR_CLASSIFIER", raising=False)
    with pytest.raises(ConfigurationError, match="classifier"):
        compose(MemoryServiceSettings, wire)
