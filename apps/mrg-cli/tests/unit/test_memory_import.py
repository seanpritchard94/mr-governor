"""``mrg memory import`` against the engine's real run API, in process (plan 4.6).

The importer behind the API is a fake that records each request and answers
a report; the run API and the run manager are the engine's own. The real
import (the reader, the inspection, the outbox) is proven in the engine's
workflow tests and on compose (``tests/compose``).
"""

from __future__ import annotations

import asyncio
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx2
import pytest
from pydantic import SecretStr

from governor_core.engine import RunRequest, RunResult
from governor_core.events import EventBus
from governor_core.memory_import import (
    MAX_HISTORY_FILE,
    MAX_SOURCES,
    ImportedSource,
    ImportReport,
    ImportRequest,
)
from governor_core.ports.call_log import InMemoryCallLog
from governor_core.ports.run_store import InMemoryRunStore
from governor_engine.api import build_app
from governor_engine.records import AuditRecorder
from governor_engine.runs import RunManager
from governor_mrg_cli.cli import CliSettings, run
from governor_mrg_cli.client import EngineClient

NOW = datetime(2026, 12, 28, tzinfo=UTC)
OPERATOR_KEY = "operator-test-key"
FIXTURES = Path(__file__).parents[4] / "domains/data-science/tests/fixtures/governor-results"
TITANIC = FIXTURES / "2026-04-19-13-07-46-Titanic-Dataset"
HEART = FIXTURES / "2026-04-20-14-28-02-heart-disease-all"


class NoRuns:
    async def run(self, request: RunRequest, cancel: asyncio.Event | None = None) -> RunResult:
        raise AssertionError("no run is submitted here")


class FakeImporter:
    def __init__(self) -> None:
        self.requests: list[ImportRequest] = []
        self.halt = False

    async def run(self, request: ImportRequest, *, run_id: str | None = None) -> ImportReport:
        self.requests.append(request)
        assert run_id is not None
        if self.halt:
            return ImportReport(
                inspection_run_id=run_id, halted="target_not_found", detail={"target_col": "y"}
            )
        return ImportReport(
            inspection_run_id=run_id,
            mem_scope="data-science:schema.abc",
            source_hash="fp",
            imported=tuple(
                ImportedSource(source=s.name, run_id=f"governor-{s.name}", facts=2)
                for s in request.sources
            ),
        )


class Engine:
    def __init__(self) -> None:
        bus = EventBus()
        store = InMemoryRunStore()
        recorder = AuditRecorder(store, InMemoryCallLog(), settle=timedelta(0))
        self.importer = FakeImporter()
        manager = RunManager(
            NoRuns(), bus, recorder, store, importer=self.importer, clock=lambda: NOW
        )
        self.app = build_app(manager, operator_key=SecretStr(OPERATOR_KEY))
        self.connected = 0
        self.settings = CliSettings(engine_url="https://engine.invalid")

    def client(self, base_url: str, verify: str | bool, key: SecretStr | None) -> EngineClient:
        self.connected += 1
        return EngineClient(
            base_url, operator_key=key, transport=httpx2.ASGITransport(app=self.app)
        )

    def mrg(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        code = run(argv, out=out, err=err, settings=self.settings, client_factory=self.client)
        return code, out.getvalue(), err.getvalue()


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    """The engine, and ``mrg`` settings that present its operator key (record 0030)."""
    key = tmp_path / "operator.key"
    key.write_text(OPERATOR_KEY + "\n")
    engine = Engine()
    engine.settings = CliSettings(engine_url="https://engine.invalid", operator_key_file=str(key))
    return engine


LAUNCH = json.dumps({"data_path": "/datasets/titanic"})


def test_import_sends_each_directorys_json_files_with_the_launch_options(engine: Engine) -> None:
    code, out, err = engine.mrg(
        "memory", "import", str(TITANIC), str(HEART), "--launch", LAUNCH, "--param", "dataset_id=t"
    )
    assert code == 0, err
    [request] = engine.importer.requests
    assert [s.name for s in request.sources] == [TITANIC.name, HEART.name]
    assert set(request.sources[0].files) == {"summary.json", "audit.jsonl"}  # not README.md
    assert request.sources[0].files["summary.json"] == (TITANIC / "summary.json").read_text()
    assert request.launch_options == {"data_path": "/datasets/titanic"}
    assert request.parameters == {"dataset_id": "t"}
    assert "scope data-science:schema.abc (inspection import-20261228-" in out
    assert f"  {TITANIC.name}: 2 facts as governor-{TITANIC.name}" in out


def test_a_halted_inspection_exits_1_and_says_why(engine: Engine) -> None:
    engine.importer.halt = True
    code, out, _ = engine.mrg("memory", "import", str(TITANIC), "--launch", LAUNCH)
    assert code == 1
    assert "halted: target_not_found {'target_col': 'y'}" in out


def test_many_directories_go_in_several_requests(engine: Engine, tmp_path: Path) -> None:
    directories = []
    for n in range(MAX_SOURCES + 3):
        directory = tmp_path / f"run-{n:02d}"
        directory.mkdir()
        (directory / "summary.json").write_text("{}")
        directories.append(str(directory))
    code, _, err = engine.mrg("memory", "import", *directories, "--launch", LAUNCH)
    assert code == 0, err
    assert [len(r.sources) for r in engine.importer.requests] == [MAX_SOURCES, 3]


def test_a_file_too_large_is_skipped_and_said(engine: Engine, tmp_path: Path) -> None:
    directory = tmp_path / "run-1"
    directory.mkdir()
    (directory / "summary.json").write_text("{}")
    (directory / "audit.jsonl").write_text("x" * (MAX_HISTORY_FILE + 1))
    code, out, _ = engine.mrg("memory", "import", str(directory), "--launch", LAUNCH)
    assert code == 0
    assert "skipped audit.jsonl (larger than" in out
    assert set(engine.importer.requests[0].sources[0].files) == {"summary.json"}


@pytest.mark.parametrize(
    "case",
    ["missing", "no-json", "bad-launch", "twice"],
)
def test_bad_directories_and_options_are_usage_errors(
    engine: Engine, tmp_path: Path, case: str
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "server.log").write_text("log")
    argv = {
        "missing": ("memory", "import", str(tmp_path / "nope"), "--launch", LAUNCH),
        "no-json": ("memory", "import", str(empty), "--launch", LAUNCH),
        "bad-launch": ("memory", "import", str(TITANIC), "--launch", "[1]"),
        "twice": ("memory", "import", str(TITANIC), str(TITANIC), "--launch", LAUNCH),
    }[case]
    code, _, err = engine.mrg(*argv)
    assert code == 2, err
    assert err.startswith("mrg: ")
    assert engine.importer.requests == []


def test_requests_are_split_to_fit_the_engines_size_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from governor_core.memory_import import HistorySource
    from governor_mrg_cli import memory

    sources = [HistorySource(name=f"r{n}", files={"s.json": "x" * 400}) for n in range(5)]
    monkeypatch.setattr(memory, "MAX_IMPORT_BYTES", 1000)
    requests = memory.batches(sources, launch_options={"p": 1}, parameters={})
    assert [len(r.sources) for r in requests] == [2, 2, 1]
    assert all(len(r.model_dump_json().encode()) <= 1000 for r in requests)
    assert [s.name for r in requests for s in r.sources] == [s.name for s in sources]
    big = [HistorySource(name="big", files={"s.json": "x" * 2000})]
    with pytest.raises(memory.SourceError, match="larger than 1000 bytes"):
        memory.batches(big, launch_options={}, parameters={})
