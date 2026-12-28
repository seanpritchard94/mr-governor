"""The migration to Mem0 (plan 4.5) as memory-service wires it: both stores written,
recall and the service still working with Mem0 stopped, and the one-time copy
started with the app."""

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx2
import pytest
import uvicorn

from governor_core.composition import compose
from governor_core.memory_migration import CompositeMemoryStore
from governor_core.ports.guard import Allow, GuardInput, Verdict
from governor_core.ports.memory import MemoryItem, item_id
from governor_memory_fs import FsMemoryStore
from governor_memory_mem0 import Mem0MemoryStore
from governor_memory_service.app import build_app
from governor_memory_service.background import BackgroundTask
from governor_memory_service.settings import MemoryServiceSettings
from governor_memory_service.tools import MemoryTools
from governor_memory_service.wiring import wire

if TYPE_CHECKING:
    from tests.conftest import Tokens  # the fixture's type only

TOKENS_ENV = (
    '{"jwks_url": "https://engine:8443/.well-known/jwks.json", "issuer": "https://engine:8443"}'
)


class AllowAll:
    async def check(self, input: GuardInput) -> Verdict:
        return Allow()


def _env(monkeypatch: pytest.MonkeyPatch, root: Path, migrate_to: dict[str, Any]) -> None:
    monkeypatch.setenv(
        "GOVERNOR_STORE", json.dumps({"adapter": "fs", "options": {"root": str(root)}})
    )
    monkeypatch.setenv("GOVERNOR_MIGRATE_TO", json.dumps(migrate_to))
    monkeypatch.setenv("GOVERNOR_TOKENS", TOKENS_ENV)
    monkeypatch.setenv(
        "GOVERNOR_CLASSIFIER",
        '{"adapter": "guard-service", "options": {"url": "https://guard-service:8443"}}',
    )


def _middleware(app: Any) -> list[type]:
    return [m.cls for m in app.user_middleware]


def test_a_migration_wires_both_stores_and_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _env(
        monkeypatch,
        tmp_path,
        {"store": {"adapter": "mem0", "options": {"base_url": "https://mem0:8443"}}},
    )
    app, report = compose(MemoryServiceSettings, wire)
    assert report.degraded == ()
    assert [r.port for r in report.resolutions] == ["memory", "memory", "guard", "guard", "monitor"]
    assert BackgroundTask in _middleware(app)


def test_a_migration_target_that_does_not_start_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A CA bundle that is not there: the adapter fails to start, so it is the null store.
    options = {"base_url": "https://mem0:8443", "ca_bundle": str(tmp_path / "missing.crt")}
    _env(monkeypatch, tmp_path, {"store": {"adapter": "mem0", "options": options}})
    app, report = compose(MemoryServiceSettings, wire)
    assert [r.port for r in report.degraded] == ["memory"]
    assert BackgroundTask not in _middleware(app)


def _call(t: MemoryTools, name: str, args: dict[str, Any], token: str) -> Any:
    return asyncio.run(t.call(name, args, authorization=f"Bearer {token}"))


def test_with_mem0_stopped_writes_fail_for_the_outbox_and_recall_still_works(
    tokens: Tokens, tmp_path: Path
) -> None:
    def refused(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    fs = FsMemoryStore(tmp_path)
    mem0 = Mem0MemoryStore(
        "https://mem0:8443", httpx2.AsyncClient(transport=httpx2.MockTransport(refused))
    )
    t = MemoryTools(
        store=CompositeMemoryStore(fs, mem0),
        guard=AllowAll(),
        classifier=AllowAll(),
        verifier=tokens.verifier(),
    )
    args = {
        "content": "age uses '?' as a null marker",
        "kind": "lesson",
        "idempotency_key": "run-1/EDA/1",
    }

    written = _call(t, "remember", args, tokens.mint())
    assert written.is_error and written.structured_content["refusal_code"] == "memory_unavailable"
    recalled = _call(t, "recall_memory", {"query": "null marker"}, tokens.phase())
    assert not recalled.is_error
    assert [i["content"] for i in recalled.structured_content["items"]] == [args["content"]]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_the_copy_starts_once_the_app_has_started_and_stops_with_it(tokens: Tokens) -> None:
    started = asyncio.Event()
    cancelled: list[bool] = []

    async def copy() -> None:
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    verifier = tokens.verifier()
    tools = MemoryTools(
        store=FsMemoryStore(Path("/nonexistent")),
        guard=AllowAll(),
        classifier=AllowAll(),
        verifier=verifier,
    )
    app = build_app(tools, verifier=verifier, background=copy)

    async def body() -> None:
        config = uvicorn.Config(
            app, host="127.0.0.1", port=_free_port(), log_config=None, lifespan="on"
        )
        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve())
        await asyncio.wait_for(started.wait(), timeout=10)
        server.should_exit = True
        await task

    asyncio.run(body())
    assert cancelled == [True]


def test_a_failed_copy_is_logged_and_the_service_keeps_serving(
    tokens: Tokens, caplog: pytest.LogCaptureFixture
) -> None:
    async def copy() -> None:
        raise RuntimeError("a bug in the copy")

    verifier = tokens.verifier()
    tools = MemoryTools(
        store=FsMemoryStore(Path("/nonexistent")),
        guard=AllowAll(),
        classifier=AllowAll(),
        verifier=verifier,
    )
    app = build_app(tools, verifier=verifier, background=copy)
    port = _free_port()

    async def body() -> int:
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None, lifespan="on")
        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        async with httpx2.AsyncClient() as http:
            status = (await http.get(f"http://127.0.0.1:{port}/healthz")).status_code
        server.should_exit = True
        await task
        return status

    assert asyncio.run(body()) == 200
    assert "background task failed" in caplog.text


def test_existing_items_reach_the_new_store(tmp_path: Path) -> None:
    fs = FsMemoryStore(tmp_path)
    item = MemoryItem(scope="ds:a", kind="lesson", content="x", idempotency_key="run-0/EDA/1")
    asyncio.run(fs.add(item))
    added: list[dict[str, Any]] = []

    def mem0(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/memories":
            added.append(json.loads(request.content))
            return httpx2.Response(200, json={"results": [{"id": "u", "event": "ADD"}]})
        return httpx2.Response(200, json={"results": []})

    target = Mem0MemoryStore(
        "https://mem0:8443", httpx2.AsyncClient(transport=httpx2.MockTransport(mem0))
    )
    report = asyncio.run(CompositeMemoryStore(fs, target).copy_existing())
    assert report.items == 1
    assert [a["metadata"]["governor_item_id"] for a in added] == [item_id("run-0/EDA/1")]
