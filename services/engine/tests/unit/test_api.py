"""The run API, the run manager and the audit recorder, over httpx2's ASGI transport."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr
from starlette.applications import Starlette
from starlette.routing import Route

from governor_core.composition import Resolver
from governor_core.engine import CANCELLED, TERMINAL_SUCCESS, RunRequest, RunResult
from governor_core.engine.backfill import ImportRefusedError
from governor_core.errors import ConfigurationError
from governor_core.events import EventBus, Origin, PhaseStarted, RunFinished, ToolCalled
from governor_core.memory_import import (
    MAX_IMPORT_BYTES,
    ImportedSource,
    ImportReport,
    ImportRequest,
)
from governor_core.output_guard import CLEARED_ENTRY
from governor_core.ports.call_log import InMemoryCallLog
from governor_core.ports.launcher import ImageRef, LaunchError
from governor_core.ports.run_store import InMemoryRunStore, StoredRef, StoreTree
from governor_engine.api import PUBLIC_ROUTES, AccessLogReceiver, build_app
from governor_engine.records import AUDIT_ENTRY, AuditRecorder
from governor_engine.runs import RunManager
from governor_engine.settings import EngineSettings
from governor_engine.wiring import Registries, wire
from governor_example.catalog import listing_server
from governor_testkit.catalog import approve_kits, write_catalog

NOW = datetime(2026, 12, 27, tzinfo=UTC)
OPERATOR_KEY = "operator-test-key"
OPERATOR = {"authorization": f"Bearer {OPERATOR_KEY}"}


class FakeEngine:
    """Publishes a short run, or waits for cancel when ``hold`` is set."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self.hold = asyncio.Event()
        self.requests: list[RunRequest] = []

    async def run(self, request: RunRequest, cancel: asyncio.Event | None = None) -> RunResult:
        self.requests.append(request)
        run_id = request.run_id
        self.bus.publish(
            PhaseStarted(run_id=run_id, origin=Origin.ENGINE, occurred_at=NOW, phase="A", visit=0)
        )
        self.bus.publish(
            ToolCalled(
                run_id=run_id,
                origin=Origin.WORKER,
                occurred_at=NOW,
                phase="A",
                visit=0,
                call_id="c1",
                tool="lab/inspect",
            )
        )
        reason = TERMINAL_SUCCESS
        if not self.hold.is_set():
            assert cancel is not None
            await cancel.wait()
            reason = CANCELLED
        self.bus.publish(
            RunFinished(
                run_id=run_id, origin=Origin.ENGINE, occurred_at=NOW, termination_reason=reason
            )
        )
        return RunResult(run_id=run_id, termination_reason=reason, started_at=NOW, finished_at=NOW)


def _service(
    store: InMemoryRunStore | None = None,
) -> tuple[FakeEngine, InMemoryRunStore, httpx2.AsyncClient]:
    bus = EventBus()
    store = store if store is not None else InMemoryRunStore()
    recorder = AuditRecorder(store, InMemoryCallLog(), settle=timedelta(0))
    recorder.attach(bus)
    engine = FakeEngine(bus)
    manager = RunManager(engine, bus, recorder, store, clock=lambda: NOW)
    client = httpx2.AsyncClient(
        transport=httpx2.ASGITransport(
            app=build_app(manager, operator_key=SecretStr(OPERATOR_KEY))
        ),
        base_url="http://engine.invalid",
        headers=OPERATOR,
    )
    return engine, store, client


def test_a_submitted_run_finishes_and_writes_its_audit_log() -> None:
    async def scenario() -> None:
        engine, store, client = _service()
        engine.hold.set()
        created = await client.post(
            "/runs",
            json={"run_id": "run-1", "models": {"fast": "m"}, "parameters": {"target_col": "y"}},
        )
        assert created.status_code == 201, created.text
        assert created.json()["status"] in ("running", "finished")
        for _ in range(100):
            view = (await client.get("/runs/run-1")).json()
            if view["status"] == "finished":
                break
            await asyncio.sleep(0)
        assert view["result"]["termination_reason"] == TERMINAL_SUCCESS
        assert engine.requests[0].models == {"fast": "m"}
        assert engine.requests[0].parameters == {"target_col": "y"}
        data = await store.read(StoredRef(run_id="run-1", tree=StoreTree.RECORDS, name=AUDIT_ENTRY))
        entries = [json.loads(line) for line in data.decode().splitlines()]
        # The fake engine's tool call reached no gateway, so the audit flags it (plan 2.4).
        assert [e["kind"] for e in entries] == [
            "phase_started",
            "tool_called",
            "run_finished",
            "audit_mismatch",
            "audit_reconciliation",
        ]
        assert [e["verified"] for e in entries] == [True, False, True, True, True]
        assert entries[1]["gateway_match"] is False
        assert entries[3]["problem"] == "invented"

    asyncio.run(scenario())


def test_one_run_at_a_time_and_cancel_ends_it() -> None:
    async def scenario() -> None:
        _, _, client = _service()
        assert (await client.post("/runs", json={"run_id": "run-1"})).status_code == 201
        busy = await client.post("/runs", json={"run_id": "run-2"})
        assert busy.status_code == 409
        assert (await client.delete("/runs/run-1")).status_code == 202
        for _ in range(100):
            view = (await client.get("/runs/run-1")).json()
            if view["status"] == "finished":
                break
            await asyncio.sleep(0)
        assert view["result"]["termination_reason"] == CANCELLED
        again = await client.post("/runs", json={"run_id": "run-3"})
        assert again.status_code == 201

    asyncio.run(scenario())


def test_the_event_stream_replays_the_run() -> None:
    async def scenario() -> None:
        engine, _, client = _service()
        engine.hold.set()
        await client.post("/runs", json={"run_id": "run-1"})
        async with client.stream("GET", "/runs/run-1/events") as response:
            assert response.status_code == 200
            kinds = [
                line.removeprefix("event: ").strip()
                async for line in response.aiter_lines()
                if line.startswith("event:")
            ]
        assert kinds == ["phase_started", "tool_called", "run_finished"]

    asyncio.run(scenario())


def test_a_run_id_with_stored_records_is_refused() -> None:
    async def scenario() -> None:
        engine, store, client = _service()
        engine.hold.set()
        ref = StoredRef(run_id="run-old", tree=StoreTree.CHECKPOINTS, name="x.json")
        await store.write(ref, b"{}")
        refused = await client.post("/runs", json={"run_id": "run-old"})
        assert refused.status_code == 409
        assert "already has checkpoints" in refused.json()["error"]
        assert engine.requests == []
        # The refusal released the slot.
        assert (await client.post("/runs", json={"run_id": "run-new"})).status_code == 201

    asyncio.run(scenario())


def test_an_engine_that_raises_still_finishes_the_run() -> None:
    async def scenario() -> None:
        engine, _, client = _service()

        async def broken(request: RunRequest, cancel: asyncio.Event | None = None) -> RunResult:
            raise OSError("disk full")

        engine.run = broken  # type: ignore[method-assign]  # swap in a failing engine
        await client.post("/runs", json={"run_id": "run-1"})
        for _ in range(100):
            view = (await client.get("/runs/run-1")).json()
            if view["status"] == "finished":
                break
            await asyncio.sleep(0)
        assert view["result"]["termination_reason"] == "failed"
        assert "disk full" in view["result"]["error"]
        async with client.stream("GET", "/runs/run-1/events") as response:
            assert [
                line async for line in response.aiter_lines() if line.startswith("event:")
            ] == []

    asyncio.run(scenario())


class GatedAuditStore(InMemoryRunStore):
    """Holds the write of ``audit.jsonl`` until ``release`` is set (the audit's settle
    wait, as the gateway's last export arrives), or fails it with ``error``."""

    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.error = error

    async def write(self, ref: StoredRef, data: bytes) -> None:
        if ref.name == AUDIT_ENTRY:
            await self.release.wait()
            if self.error is not None:
                raise self.error
        await super().write(ref, data)


async def _until_status(
    client: httpx2.AsyncClient, run_id: str, status: str
) -> dict[str, Any]:  # Any: the view's JSON, read field by field like the other tests do
    for _ in range(200):
        view: dict[str, Any] = (await client.get(f"/runs/{run_id}")).json()
        if view["status"] == status:
            return view
        await asyncio.sleep(0)
    raise AssertionError(f"run {run_id} never reached {status}: {view}")


async def _kinds(client: httpx2.AsyncClient, run_id: str) -> list[str]:
    async with client.stream("GET", f"/runs/{run_id}/events") as response:
        return [
            line.removeprefix("event: ").strip()
            async for line in response.aiter_lines()
            if line.startswith("event:")
        ]


def test_a_run_is_not_finished_until_its_audit_log_is_written() -> None:
    """Review queue 2.6 item 14: the result and the end of the event stream used to
    come before ``audit.jsonl``, so a client fetching the files then missed it."""

    async def scenario() -> None:
        store = GatedAuditStore()
        engine, _, client = _service(store)
        engine.hold.set()
        await client.post("/runs", json={"run_id": "run-1"})
        view = await _until_status(client, "run-1", "auditing")
        assert view["result"] is None and view["records_error"] is None
        stream = asyncio.create_task(_kinds(client, "run-1"))
        for _ in range(50):
            await asyncio.sleep(0)
        # The stream holds back run_finished, and no audit log is listed yet.
        assert not stream.done()
        names = (await client.get("/runs/run-1/files/records")).json()["names"]
        assert AUDIT_ENTRY not in names
        # The slot is still the run's: auditing is part of it.
        assert (await client.post("/runs", json={"run_id": "run-2"})).status_code == 409

        store.release.set()
        assert await stream == ["phase_started", "tool_called", "run_finished"]
        view = (await client.get("/runs/run-1")).json()
        assert view["status"] == "finished"
        assert view["result"]["termination_reason"] == TERMINAL_SUCCESS
        assert view["records_error"] is None
        names = (await client.get("/runs/run-1/files/records")).json()["names"]
        assert AUDIT_ENTRY in names

    asyncio.run(scenario())


def test_a_failed_audit_write_is_on_the_finished_run() -> None:
    async def scenario() -> None:
        store = GatedAuditStore(error=OSError("read-only volume"))
        store.release.set()
        engine, _, client = _service(store)
        engine.hold.set()
        await client.post("/runs", json={"run_id": "run-1"})
        view = await _until_status(client, "run-1", "finished")
        assert view["result"]["termination_reason"] == TERMINAL_SUCCESS
        assert view["records_error"] == "audit: OSError: read-only volume"
        assert await _kinds(client, "run-1") == ["phase_started", "tool_called", "run_finished"]

    asyncio.run(scenario())


def test_records_the_engine_could_not_write_are_on_the_finished_run() -> None:
    async def scenario() -> None:
        engine, _, client = _service()
        engine.hold.set()
        original = engine.run

        async def lost(request: RunRequest, cancel: asyncio.Event | None = None) -> RunResult:
            result = await original(request, cancel)
            return result.model_copy(update={"records_error": "OSError: disk full"})

        engine.run = lost  # type: ignore[method-assign]  # an engine whose summary write failed
        await client.post("/runs", json={"run_id": "run-1"})
        view = await _until_status(client, "run-1", "finished")
        assert view["records_error"] == "records: OSError: disk full"
        # The stored summary's field stays out of the result the API serves.
        assert "records_error" not in view["result"]

    asyncio.run(scenario())


def test_bad_requests() -> None:
    async def scenario() -> None:
        _, _, client = _service()
        assert (await client.post("/runs", json={"unknown": 1})).status_code == 422
        assert (await client.post("/runs", json={"run_id": "bad id!"})).status_code == 422
        assert (await client.get("/runs/nope")).status_code == 404
        assert (await client.delete("/runs/nope")).status_code == 404
        assert (await client.get("/runs/nope/events")).status_code == 404

    asyncio.run(scenario())


def test_without_a_domain_only_health_answers() -> None:
    async def scenario() -> None:
        service = wire(EngineSettings(), Resolver(), Registries())
        assert service.manager is None
        client = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=service.app), base_url="http://engine.invalid"
        )
        assert (await client.get("/healthz")).status_code == 200
        # No key configured: every operator route refuses, before it says why it cannot serve.
        assert (await client.post("/runs", json={})).status_code == 401

    asyncio.run(scenario())


def test_the_engines_registries_find_the_run_store_and_launcher_adapters(tmp_path: Path) -> None:
    """The compose stack selects them by name; the engine finds them through entry points."""
    registries = Registries()
    store = registries.run_store.resolve("fs", {"root": str(tmp_path)})
    launcher = registries.launcher.resolve(
        "docker",
        {
            "network": {"gateway_container": "gw"},
            "run_store": {"volume": "mrg-runstore", "local_root": str(tmp_path)},
            "gateway": {"admin_url": "http://gw:15000", "mcp_url": "https://gw:8443"},
        },
    )
    assert type(store.instance).__name__ == "FsRunStore" and not store.degraded
    assert type(launcher.instance).__name__ == "DockerLauncher" and not launcher.degraded


def test_a_runs_records_and_artifacts_are_served_from_the_store() -> None:
    async def scenario() -> None:
        engine, store, client = _service()
        engine.hold.set()
        await client.post("/runs", json={"run_id": "run-1"})
        await asyncio.sleep(0.05)
        await store.write(
            StoredRef(run_id="run-1", tree=StoreTree.ARTIFACTS, name="out/submission.csv"),
            b"id,y\n1,0\n",
        )
        await store.write(
            StoredRef(run_id="run-1", tree=StoreTree.CHECKPOINTS, name="phase_0_A/visit_0.pkl"),
            b"pickle",
        )
        # The engine's output guard cleared them as the run ended (G6, plan 6.5).
        await store.write(
            StoredRef(run_id="run-1", tree=StoreTree.RECORDS, name=CLEARED_ENTRY), b"{}"
        )
        records = await client.get("/runs/run-1/files/records")
        assert records.status_code == 200
        assert AUDIT_ENTRY in records.json()["names"]
        artifacts = await client.get("/runs/run-1/files/artifacts")
        assert artifacts.json() == {
            "run_id": "run-1",
            "tree": "artifacts",
            "names": ["out/submission.csv"],
        }
        entry = await client.get("/runs/run-1/files/artifacts/out/submission.csv")
        assert entry.status_code == 200
        assert entry.content == b"id,y\n1,0\n"
        # Checkpoints are pickles: never served.
        assert (await client.get("/runs/run-1/files/checkpoints")).status_code == 400
        assert (
            await client.get("/runs/run-1/files/checkpoints/phase_0_A/visit_0.pkl")
        ).status_code == 400
        assert (await client.get("/runs/run-1/files/artifacts/missing.csv")).status_code == 404
        assert (await client.get("/runs/run-1/files/artifacts/a/../b")).status_code in (400, 404)
        assert (await client.get("/runs/bad%2Fid/files/records")).status_code in (400, 404)
        assert (await client.get("/runs/run-1/files/nope")).status_code == 400
        # A run this process never saw is still read from the store.
        await store.write(
            StoredRef(run_id="run-0", tree=StoreTree.RECORDS, name="summary.json"), b"{}"
        )
        old = await client.get("/runs/run-0/files/records/summary.json")
        assert old.status_code == 200
        assert old.content == b"{}"

    asyncio.run(scenario())


# ----- memory imports (plan 4.6) -------------------------------------------------------


class FakeImporter:
    """Answers each import with a report, refuses on request, or waits on ``hold``."""

    def __init__(self) -> None:
        self.requests: list[tuple[ImportRequest, str | None]] = []
        self.hold: asyncio.Event | None = None
        self.started = asyncio.Event()

    async def run(self, request: ImportRequest, *, run_id: str | None = None) -> ImportReport:
        self.requests.append((request, run_id))
        self.started.set()
        if self.hold is not None:
            await self.hold.wait()
        if request.sources[0].name == "refused":
            raise ImportRefusedError("refused: not a run")
        if request.sources[0].name == "boom":
            raise LaunchError("ds-tools did not become ready")
        return ImportReport(
            inspection_run_id=run_id or "x",
            mem_scope="lab:key.1",
            imported=(
                ImportedSource(source="a", run_id="old-a", facts=1, keys=("old-a/import/0",)),
            ),
        )


def _import_service(
    importer: FakeImporter | None,
) -> tuple[FakeEngine, httpx2.AsyncClient]:
    bus = EventBus()
    store = InMemoryRunStore()
    recorder = AuditRecorder(store, InMemoryCallLog(), settle=timedelta(0))
    engine = FakeEngine(bus)
    manager = RunManager(engine, bus, recorder, store, importer=importer, clock=lambda: NOW)
    client = httpx2.AsyncClient(
        transport=httpx2.ASGITransport(
            app=build_app(manager, operator_key=SecretStr(OPERATOR_KEY))
        ),
        base_url="http://engine.invalid",
        headers=OPERATOR,
    )
    return engine, client


IMPORT = {"sources": [{"name": "a", "files": {"summary.json": "{}"}}], "launch_options": {"p": 1}}


def test_an_import_is_run_and_its_report_returned() -> None:
    async def scenario() -> None:
        importer = FakeImporter()
        _, client = _import_service(importer)
        answer = await client.post("/memory/imports", json=IMPORT)
        assert answer.status_code == 200, answer.text
        report = ImportReport.model_validate_json(answer.content)
        assert report.mem_scope == "lab:key.1"
        [(request, run_id)] = importer.requests
        assert request.launch_options == {"p": 1}
        assert run_id is not None and run_id.startswith("import-20261227-")
        assert report.inspection_run_id == run_id

    asyncio.run(scenario())


def test_withheld_output_and_a_running_runs_artifacts_are_not_served() -> None:
    """G6 (plan 6.5): artifacts once the output guard has screened them; never what it withheld."""

    async def scenario() -> None:
        engine, store, client = _service()
        await client.post("/runs", json={"run_id": "run-1"})  # held until cancelled
        artifact = StoredRef(run_id="run-1", tree=StoreTree.ARTIFACTS, name="report.md")
        await store.write(artifact, b"draft")
        busy = await client.get("/runs/run-1/files/artifacts")
        assert busy.status_code == 409
        assert (await client.get("/runs/run-1/files/artifacts/report.md")).status_code == 409
        # The records stay readable while the run runs (the audit log, say).
        assert (await client.get("/runs/run-1/files/records")).status_code == 200
        await client.delete("/runs/run-1")
        for _ in range(100):
            if (await client.get("/runs/run-1")).json()["status"] == "finished":
                break
            await asyncio.sleep(0)
        # Finished, but not cleared (this fake engine has no output guard): still refused.
        assert (await client.get("/runs/run-1/files/artifacts/report.md")).status_code == 409
        cleared = StoredRef(run_id="run-1", tree=StoreTree.RECORDS, name=CLEARED_ENTRY)
        await store.write(cleared, b"{}")
        assert (await client.get("/runs/run-1/files/artifacts/report.md")).content == b"draft"
        for name in ("withheld/domain_outcome.json", "withheld/artifacts/leak.md"):
            await store.write(StoredRef(run_id="run-1", tree=StoreTree.RECORDS, name=name), b"x")
        names = (await client.get("/runs/run-1/files/records")).json()["names"]
        assert not [n for n in names if n.startswith("withheld/")]
        withheld = await client.get("/runs/run-1/files/records/withheld/domain_outcome.json")
        assert withheld.status_code == 404


def _all_routes_app(manager: RunManager | None) -> Starlette:
    """Every route the engine can serve, ``POST /v1/logs`` included."""
    return build_app(
        manager,
        operator_key=SecretStr(OPERATOR_KEY),
        access_log=AccessLogReceiver(key=SecretStr("log-key"), ingest=lambda body: 0),
    )


def _operator_routes(app: Starlette) -> list[tuple[str, str]]:
    found = [
        (method, route.path)
        for route in app.routes
        if isinstance(route, Route)
        for method in sorted(route.methods or ())
        if method != "HEAD"
    ]
    assert set(PUBLIC_ROUTES) <= set(found)
    return [r for r in found if r not in PUBLIC_ROUTES]


def _concrete(path: str) -> str:
    return (
        path.replace("{run_id}", "run-1").replace("{tree}", "records").replace("{name:path}", "a")
    )


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"authorization": "Bearer someone-else"},
        {"authorization": "Bearer log-key"},  # another credential the engine knows
        {"authorization": OPERATOR_KEY},  # not as a bearer token
    ],
    ids=["no token", "wrong key", "access-log key", "no scheme"],
)
def test_every_operator_route_refuses_a_caller_without_the_operator_key(
    headers: dict[str, str],
) -> None:
    """Record 0030: the worker reaches this API, so every route outside the
    public four (health, JWKS, refresh, access log) answers only the key. The
    routes are read from the app itself, so a new route cannot skip the check."""
    app = _all_routes_app(_manager())
    routes = _operator_routes(app)
    assert {path for _, path in routes} >= {
        "/runs",
        "/runs/{run_id}",
        "/runs/{run_id}/events",
        "/runs/{run_id}/files/{tree}",
        "/runs/{run_id}/files/{tree}/{name:path}",
        "/catalog/tools",
    }

    async def scenario() -> None:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://engine.invalid"
        ) as bare:
            for method, path in routes:
                reply = await bare.request(method, _concrete(path), headers=headers, json={})
                assert reply.status_code == 401, (method, path, reply.status_code)
                assert reply.headers["www-authenticate"] == "Bearer"

    asyncio.run(scenario())


def test_with_an_output_guard_only_cleared_artifacts_are_served() -> None:
    """A run that never ended, or whose screen failed, has no clearance: nothing is served."""

    async def scenario() -> None:
        _, store, client = _service()
        artifact = StoredRef(run_id="old-run", tree=StoreTree.ARTIFACTS, name="report.md")
        await store.write(artifact, b"unscreened")
        refused = await client.get("/runs/old-run/files/artifacts/report.md")
        assert refused.status_code == 409
        assert "not cleared" in refused.json()["error"]
        assert (await client.get("/runs/old-run/files/artifacts")).status_code == 409
        cleared = StoredRef(run_id="old-run", tree=StoreTree.RECORDS, name=CLEARED_ENTRY)
        await store.write(cleared, b"{}")
        assert (await client.get("/runs/old-run/files/artifacts/report.md")).content == (
            b"unscreened"
        )
        assert (await client.get("/runs/old-run/files/records")).json()["names"] == []

    asyncio.run(scenario())


def test_the_engines_registries_find_the_output_guard_adapter() -> None:
    """The stack's G6 (plan 6.5): guard-service's client, found by entry point."""
    guard = Registries().guard.resolve("guard-service", {"url": "https://guard-service:8443"})
    assert type(guard.instance).__name__ == "RemoteGuard" and not guard.degraded


def _manager() -> RunManager:
    bus = EventBus()
    store = InMemoryRunStore()
    recorder = AuditRecorder(store, InMemoryCallLog(), settle=timedelta(0))
    return RunManager(FakeEngine(bus), bus, recorder, store, clock=lambda: NOW)


def test_without_an_operator_key_every_operator_route_refuses_everyone() -> None:
    manager = _manager()
    app = build_app(manager)

    async def scenario() -> None:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://engine.invalid"
        ) as client:
            for method, path in _operator_routes(_all_routes_app(manager)):
                if path == "/v1/logs":
                    continue
                for headers in ({}, OPERATOR):
                    reply = await client.request(method, _concrete(path), headers=headers)
                    assert reply.status_code == 401, (method, path)

    asyncio.run(scenario())


def test_an_import_waits_its_turn_like_a_run() -> None:
    async def scenario() -> None:
        importer = FakeImporter()
        importer.hold = asyncio.Event()
        engine, client = _import_service(importer)
        pending = asyncio.ensure_future(client.post("/memory/imports", json=IMPORT))
        await importer.started.wait()
        busy = await client.post("/runs", json={"run_id": "run-1"})
        assert busy.status_code == 409 and "import-" in busy.text
        importer.hold.set()
        assert (await pending).status_code == 200
        assert (await client.post("/runs", json={"run_id": "run-1"})).status_code == 201
        busy = await client.post("/memory/imports", json=IMPORT)
        assert busy.status_code == 409
        await client.delete("/runs/run-1")

    asyncio.run(scenario())


def test_the_public_routes_need_no_operator_key() -> None:
    async def scenario() -> None:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=_all_routes_app(None)),
            base_url="http://engine.invalid",
        ) as client:
            assert (await client.get("/healthz")).status_code == 200
            # Each answers for its own reason (no issuer, no tokens, no log key), never 401
            # for want of the operator key.
            assert (await client.get("/.well-known/jwks.json")).status_code == 503
            assert (await client.post("/tokens/refresh")).status_code == 503
            assert (await client.post("/v1/logs")).status_code == 401  # the log key's own check
            refused = await client.post("/v1/logs", headers={"authorization": "Bearer log-key"})
            assert refused.status_code == 415

    asyncio.run(scenario())


def test_import_refusals() -> None:
    async def scenario() -> None:
        _, client = _import_service(FakeImporter())
        refused = await client.post(
            "/memory/imports", json={"sources": [{"name": "refused", "files": {}}]}
        )
        assert refused.status_code == 422 and "not a run" in refused.text
        invalid = await client.post("/memory/imports", json={"sources": []})
        assert invalid.status_code == 422
        bad_name = await client.post(
            "/memory/imports", json={"sources": [{"name": "../x", "files": {}}]}
        )
        assert bad_name.status_code == 422
        failed = await client.post(
            "/memory/imports", json={"sources": [{"name": "boom", "files": {}}]}
        )
        assert failed.status_code == 502
        assert (
            failed.json()["error"]
            == "the import failed: LaunchError: ds-tools did not become ready"
        )
        huge = {"sources": [{"name": "a", "files": {"a.json": "x" * MAX_IMPORT_BYTES}}]}
        assert (await client.post("/memory/imports", json=huge)).status_code == 413
        _, unable = _import_service(None)
        assert (await unable.post("/memory/imports", json=IMPORT)).status_code == 503

    asyncio.run(scenario())


def test_the_wired_engine_needs_an_operator_key(tmp_path: Path) -> None:
    notes = ImageRef(repository="mr-governor/example", digest="sha256:" + "0" * 64)
    settings = {
        "domain": {"adapter": "example"},
        "worker_url": "https://worker.invalid",
        "tool_catalog": write_catalog(
            tmp_path / "catalog.json", approve_kits({"library": (listing_server(), notes)}).catalog
        ),
        # G6 (plan 6.5): a domain needs its output guard; never called here.
        "output_guard": {
            "adapter": "guard-service",
            "options": {"url": "https://guard-service.invalid:8443"},
        },
    }
    with pytest.raises(ConfigurationError, match="GOVERNOR_OPERATOR_KEY_FILE"):
        wire(EngineSettings.model_validate(settings), Resolver(), Registries())
    (tmp_path / "empty.key").write_text("\n")
    with pytest.raises(ConfigurationError, match="is empty"):
        wire(
            EngineSettings.model_validate(
                {**settings, "operator_key_file": str(tmp_path / "empty.key")}
            ),
            Resolver(),
            Registries(),
        )
