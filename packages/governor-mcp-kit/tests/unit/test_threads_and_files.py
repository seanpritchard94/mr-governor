"""Thread counts from the CPU limit, and the RunStore client's boundaries."""

import asyncio
from pathlib import Path

import pytest

from governor_core.ports.run_store import InMemoryRunStore, StoredRef, StoreTree
from governor_mcp_kit.run_files import RunFiles, RunFilesError
from governor_mcp_kit.threads import cpu_limit, thread_env


def test_cpu_limit_reads_the_cgroup_quota(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("governor_mcp_kit.threads._host_cpus", lambda: 16)
    cpu_max = tmp_path / "cpu.max"
    cpu_max.write_text("250000 100000\n")
    assert cpu_limit(cpu_max) == 3
    cpu_max.write_text("max 100000\n")
    assert cpu_limit(cpu_max) == 16
    assert cpu_limit(tmp_path / "absent") == 16
    cpu_max.write_text("garbage")
    assert cpu_limit(cpu_max) == 16


def test_thread_env_keeps_explicit_settings() -> None:
    env = thread_env({"OMP_NUM_THREADS": "1", "PATH": "/bin"}, 4)
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "4"
    assert env["PATH"] == "/bin"


def test_run_files_write_only_their_own_runs_tool_trees() -> None:
    store = InMemoryRunStore()
    files = RunFiles(store, "run-2")

    async def body() -> None:
        ref = await files.write(StoreTree.ARTIFACTS, "submission.csv", b"id,y\n")
        assert str(ref) == "artifacts/run-2/submission.csv"
        assert await files.read(StoreTree.ARTIFACTS, "submission.csv") == b"id,y\n"
        await store.write(
            StoredRef(run_id="run-1", tree=StoreTree.ARTIFACTS, name="oofs/a.pkl"), b"old"
        )
        assert await files.read(StoreTree.ARTIFACTS, "oofs/a.pkl", run_id="run-1") == b"old"
        listed = await files.list(StoreTree.ARTIFACTS, "oofs/", run_id="run-1")
        assert [r.name for r in listed] == ["oofs/a.pkl"]
        with pytest.raises(RunFilesError):
            await files.write(StoreTree.RECORDS, "audit.jsonl", b"forged")
        with pytest.raises(RunFilesError):
            await files.read(StoreTree.RECORDS, "audit.jsonl")
        with pytest.raises(ValueError):
            await files.write(StoreTree.ARTIFACTS, "../run-1/submission.csv", b"x")
        with pytest.raises(ValueError):
            await files.write(StoreTree.ARTIFACTS, "/etc/passwd", b"x")

    asyncio.run(body())
