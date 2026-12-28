"""``mrg`` against the engine's real run API, in process (httpx2's ASGI transport).

The engine's workflow is a fake that publishes a short run and writes an
artifact; the run API, the run manager, the audit recorder and the run store
are the engine's own. What this does not prove: HTTPS to a real engine and a
real run (the compose layer, ``tests/compose``).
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

from governor_core.engine import FAILED, TERMINAL_SUCCESS, RunRequest, RunResult
from governor_core.events import EventBus, Origin, PhaseStarted, RunFinished
from governor_core.output_guard import CLEARED_ENTRY
from governor_core.ports.call_log import InMemoryCallLog
from governor_core.ports.run_store import InMemoryRunStore, StoredRef, StoreTree
from governor_engine.api import build_app
from governor_engine.records import AuditRecorder
from governor_engine.runs import RunManager
from governor_mrg_cli.cli import CliSettings, run
from governor_mrg_cli.client import EngineClient

NOW = datetime(2026, 12, 27, tzinfo=UTC)
OPERATOR_KEY = "operator-test-key"


@pytest.fixture(autouse=True)
def operator_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The operator's key, which every call to the engine presents (record 0030)."""
    path = tmp_path / "operator.key"
    path.write_text(OPERATOR_KEY + "\n")
    monkeypatch.setenv("MRG_OPERATOR_KEY_FILE", str(path))
    return path


class FakeEngine:
    def __init__(self, bus: EventBus, store: InMemoryRunStore, *, clears_artifacts: bool) -> None:
        self.clears_artifacts = clears_artifacts
        self.bus = bus
        self.store = store
        self.requests: list[RunRequest] = []
        self.reason = TERMINAL_SUCCESS
        self.records_error: str | None = None

    async def run(self, request: RunRequest, cancel: asyncio.Event | None = None) -> RunResult:
        self.requests.append(request)
        run_id = request.run_id
        self.bus.publish(
            PhaseStarted(run_id=run_id, origin=Origin.ENGINE, occurred_at=NOW, phase="A", visit=0)
        )
        await self.store.write(
            StoredRef(run_id=run_id, tree=StoreTree.ARTIFACTS, name="out/submission.csv"),
            b"id,y\n1,0\n",
        )
        if self.clears_artifacts:  # as the engine's output guard does (G6, plan 6.5)
            await self.store.write(
                StoredRef(run_id=run_id, tree=StoreTree.RECORDS, name=CLEARED_ENTRY), b"{}"
            )
        self.bus.publish(
            RunFinished(
                run_id=run_id, origin=Origin.ENGINE, occurred_at=NOW, termination_reason=self.reason
            )
        )
        return RunResult(
            run_id=run_id,
            termination_reason=self.reason,
            domain_outcome={"score": 1.0},
            started_at=NOW,
            finished_at=NOW,
            records_error=self.records_error,
        )


class Engine:
    """The engine's API over a fake workflow, and a client factory for ``mrg``."""

    def __init__(self, *, clears_artifacts: bool = True) -> None:
        bus = EventBus()
        self.store = InMemoryRunStore()
        recorder = AuditRecorder(self.store, InMemoryCallLog(), settle=timedelta(0))
        recorder.attach(bus)
        self.workflow = FakeEngine(bus, self.store, clears_artifacts=clears_artifacts)
        self.app = build_app(
            RunManager(self.workflow, bus, recorder, self.store, clock=lambda: NOW),
            operator_key=SecretStr(OPERATOR_KEY),
        )
        self.verify: list[str | bool] = []

    def client(self, base_url: str, verify: str | bool, key: SecretStr | None) -> EngineClient:
        self.verify.append(verify)
        return EngineClient(
            base_url, operator_key=key, transport=httpx2.ASGITransport(app=self.app)
        )

    def mrg(self, *argv: str, settings: CliSettings | None = None) -> tuple[int, str, str]:
        # Built per call, so it reads the operator key's path from the fixture's environment.
        settings = settings or CliSettings(engine_url="https://engine.invalid")
        out, err = io.StringIO(), io.StringIO()
        code = run(argv, out=out, err=err, settings=settings, client_factory=self.client)
        return code, out.getvalue(), err.getvalue()


@pytest.fixture
def engine() -> Engine:
    return Engine()


def test_submit_and_follow_prints_the_events_and_the_result(engine: Engine) -> None:
    code, out, err = engine.mrg(
        "submit",
        "--run-id",
        "run-1",
        "--launch",
        '{"topic": "Tides"}',
        "--param",
        "target_col=churned",
        "--param",
        "target_score=0.9",
        "--model",
        "standard=claude-haiku-4-5",
        "--no-resume",
        "--follow",
    )
    assert (code, err) == (0, "")
    request = engine.workflow.requests[0]
    assert request.run_id == "run-1"
    assert request.launch_options == {"topic": "Tides"}
    assert request.parameters == {"target_col": "churned", "target_score": 0.9}
    assert request.models == {"standard": "claude-haiku-4-5"}
    assert request.resume is False
    lines = out.splitlines()
    assert lines[0] == "submitted run-1"
    assert lines[1].startswith("phase_started ")
    assert json.loads(lines[1].split(" ", 1)[1])["phase"] == "A"
    assert lines[2].startswith("run_finished ")
    assert "run run-1: terminal_success" in out
    assert '"score": 1.0' in out


def test_restart_from_keeps_resume_and_names_the_phase(engine: Engine) -> None:
    code, _, _ = engine.mrg("submit", "--run-id", "run-2", "--restart-from", "Write")
    assert code == 0
    request = engine.workflow.requests[0]
    assert request.restart_from == "Write"
    assert request.resume is True


def test_a_run_that_did_not_succeed_exits_1(engine: Engine) -> None:
    engine.workflow.reason = FAILED
    code, out, _ = engine.mrg("submit", "--run-id", "run-3", "--follow")
    assert code == 1
    assert "run run-3: failed" in out


def test_results_fetches_the_records_and_artifacts(engine: Engine, tmp_path: Path) -> None:
    assert engine.mrg("submit", "--run-id", "run-4", "--follow")[0] == 0
    code, out, _ = engine.mrg("results", "run-4", "--output", str(tmp_path))
    assert code == 0
    assert "run run-4: terminal_success" in out
    run_dir = tmp_path / "run-4"
    assert (run_dir / "artifacts" / "out" / "submission.csv").read_bytes() == b"id,y\n1,0\n"
    assert (run_dir / "records" / "audit.jsonl").exists()


def test_results_fetch_the_records_when_the_output_guard_has_not_cleared_the_artifacts(
    tmp_path: Path,
) -> None:
    """G6 (plan 6.5): the fake run writes no clearance, so its artifacts are refused."""
    engine = Engine(clears_artifacts=False)
    assert engine.mrg("submit", "--run-id", "run-6", "--follow")[0] == 0
    code, out, _ = engine.mrg("results", "run-6", "--output", str(tmp_path))
    assert code == 0
    assert "artifacts not fetched" in out and "not cleared" in out
    assert (tmp_path / "run-6" / "records" / "audit.jsonl").exists()
    assert not (tmp_path / "run-6" / "artifacts").exists()


def test_a_run_whose_records_were_not_written_exits_1(engine: Engine, tmp_path: Path) -> None:
    """A lost record is visible (record 0031): ``--follow``, ``status`` and ``results`` say so."""
    engine.workflow.records_error = "OSError: disk full"
    code, out, _ = engine.mrg("submit", "--run-id", "run-6", "--follow")
    assert code == 1
    assert "run run-6: terminal_success" in out
    assert "records not written: records: OSError: disk full" in out
    assert engine.mrg("status", "run-6")[0] == 1
    code, out, _ = engine.mrg("results", "run-6", "--output", str(tmp_path))
    assert code == 1 and "records not written" in out


def test_status_and_events_of_a_finished_run(engine: Engine) -> None:
    engine.mrg("submit", "--run-id", "run-5", "--follow")
    code, out, _ = engine.mrg("status", "run-5")
    assert code == 0
    assert out.startswith("run run-5: finished")
    code, out, _ = engine.mrg("events", "run-5")
    assert code == 0
    assert out.splitlines()[0].startswith("phase_started ")


def test_an_unknown_run_is_an_engine_error(engine: Engine) -> None:
    code, _, err = engine.mrg("status", "nope")
    assert code == 2
    assert "HTTP 404" in err


@pytest.mark.parametrize(
    "argv",
    [
        ("submit", "--launch", "[1]"),
        ("submit", "--launch", "{"),
        ("submit", "--param", "novalue"),
        ("submit", "--no-resume", "--restart-from", "A"),
        ("submit", "--launch", "{}", "--launch-file", "x.json"),
    ],
)
def test_bad_options_are_refused_before_connecting(engine: Engine, argv: tuple[str, ...]) -> None:
    code, _, err = engine.mrg(*argv)
    assert code == 2
    assert err.startswith("mrg: ")
    assert engine.verify == []


def test_the_ca_file_comes_from_the_option_then_the_settings(engine: Engine) -> None:
    engine.mrg("status", "nope", settings=CliSettings(ca_file="/env/ca.crt"))
    engine.mrg("--ca-file", "/opt/ca.crt", "status", "nope", settings=CliSettings(ca_file="/e"))
    engine.mrg("status", "nope", settings=CliSettings())
    assert engine.verify == ["/env/ca.crt", "/opt/ca.crt", True]


def test_an_unsafe_entry_name_from_the_engine_is_refused(tmp_path: Path) -> None:
    from governor_mrg_cli.cli import _safe_path
    from governor_mrg_cli.client import EngineError

    assert _safe_path(tmp_path, "a/b.csv") == tmp_path / "a" / "b.csv"
    for name in ("../x", "/etc/passwd", "a/../../x", ""):
        with pytest.raises(EngineError):
            _safe_path(tmp_path, name)


def test_results_of_a_run_an_earlier_engine_finished_come_from_the_store(
    engine: Engine, tmp_path: Path
) -> None:
    asyncio.run(
        engine.store.write(
            StoredRef(run_id="old-run", tree=StoreTree.RECORDS, name="summary.json"), b"{}"
        )
    )
    code, out, _ = engine.mrg("results", "old-run", "--output", str(tmp_path))
    assert code == 0
    assert "not in this engine's memory" in out
    assert (tmp_path / "old-run" / "records" / "summary.json").read_bytes() == b"{}"
    code, _, err = engine.mrg("results", "old-run")
    assert code == 2 and "HTTP 404" in err


def test_a_missing_ca_file_is_an_error_not_a_traceback(tmp_path: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    settings = CliSettings(ca_file=str(tmp_path / "missing.crt"))
    code = run(("status", "r"), out=out, err=err, settings=settings)
    assert code == 2
    assert err.getvalue().startswith("mrg: cannot load the CA file")


def test_every_command_presents_the_operator_key(
    engine: Engine, operator_key: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Record 0030: the engine answers its run routes only to the operator's key."""
    assert engine.mrg("submit", "--run-id", "run-1", "--follow")[0] == 0
    argv: tuple[str, ...]
    for argv in (("status", "run-1"), ("events", "run-1"), ("results", "run-1")):
        assert engine.mrg(*argv)[0] == 0, argv
    operator_key.write_text("someone-else")
    for argv in (("status", "run-1"), ("cancel", "run-1"), ("submit", "--run-id", "run-2")):
        code, _, err = engine.mrg(*argv)
        assert code == 2 and "HTTP 401" in err, (argv, err)
    monkeypatch.delenv("MRG_OPERATOR_KEY_FILE")
    code, _, err = engine.mrg("status", "run-1")
    assert code == 2 and "MRG_OPERATOR_KEY_FILE" in err
    assert engine.verify == [True] * 7  # the last one never connected
