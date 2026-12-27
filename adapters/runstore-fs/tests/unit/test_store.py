"""Behaviour of the file-system run store beyond the port contract."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from governor_core.ports.run_store import (
    EntryNotFoundError,
    RunStoreError,
    StoredRef,
    StoreTree,
)
from governor_core.registry import AdapterOptionsError
from governor_runstore_fs import TEMP_PREFIX, FsRunStore
from governor_runstore_fs.loader import load


def _ref(name: str, run_id: str = "run-a", tree: StoreTree = StoreTree.CHECKPOINTS) -> StoredRef:
    return StoredRef(run_id=run_id, tree=tree, name=name)


def test_trees_use_the_plan_layout(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)

    async def go() -> None:
        await store.write(_ref("summary.json", tree=StoreTree.RECORDS), b"r")
        await store.write(_ref("oofs/m.npy", tree=StoreTree.ARTIFACTS), b"a")
        await store.write(_ref("phase_0_EDA/visit_0.pkl"), b"c")

    asyncio.run(go())
    assert (tmp_path / "runs/run-a/summary.json").read_bytes() == b"r"
    assert (tmp_path / "results/run-a/oofs/m.npy").read_bytes() == b"a"
    assert (tmp_path / "checkpoints/run-a/phase_0_EDA/visit_0.pkl").read_bytes() == b"c"


def test_a_failed_write_keeps_the_earlier_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("ckpt.pkl"), b"committed"))

    def crash(src: object, dst: object, **_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(RunStoreError, match="disk full"):
        asyncio.run(store.write(_ref("ckpt.pkl"), b"half"))
    monkeypatch.undo()
    assert asyncio.run(store.read(_ref("ckpt.pkl"))) == b"committed"
    leftovers = [p.name for p in (tmp_path / "checkpoints/run-a").iterdir()]
    assert leftovers == ["ckpt.pkl"]


def test_temporary_files_are_not_listed(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("a.pkl"), b"."))
    (tmp_path / "checkpoints/run-a" / f"{TEMP_PREFIX}dead").write_bytes(b"crash leftover")
    listed = asyncio.run(store.list("run-a", StoreTree.CHECKPOINTS))
    assert [r.name for r in listed] == ["a.pkl"]


def test_the_temporary_prefix_cannot_name_an_entry(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    with pytest.raises(RunStoreError, match="reserved prefix"):
        asyncio.run(store.write(_ref(f"x/{TEMP_PREFIX}1"), b"."))


def test_a_symbolic_link_cannot_lead_out_of_the_run(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("summary.json", tree=StoreTree.RECORDS), b"engine only"))
    run_dir = tmp_path / "results/run-a"
    run_dir.mkdir(parents=True)
    (run_dir / "escape").symlink_to(tmp_path / "runs/run-a")
    (run_dir / "file").symlink_to(tmp_path / "runs/run-a/summary.json")
    with pytest.raises(RunStoreError, match="outside"):
        asyncio.run(store.read(_ref("escape/summary.json", tree=StoreTree.ARTIFACTS)))
    with pytest.raises(RunStoreError, match="outside"):
        asyncio.run(store.write(_ref("escape/summary.json", tree=StoreTree.ARTIFACTS), b"x"))
    with pytest.raises(RunStoreError, match="outside"):
        asyncio.run(store.read(_ref("file", tree=StoreTree.ARTIFACTS)))
    with pytest.raises(RunStoreError, match="outside"):
        asyncio.run(store.delete(_ref("escape/summary.json", tree=StoreTree.ARTIFACTS)))
    assert asyncio.run(store.list("run-a", StoreTree.ARTIFACTS)) == ()
    # Deleting an entry that is a link removes the link, never its target.
    asyncio.run(store.delete(_ref("file", tree=StoreTree.ARTIFACTS)))
    assert not (run_dir / "file").is_symlink()
    assert (tmp_path / "runs/run-a/summary.json").read_bytes() == b"engine only"


def test_writing_below_an_entry_is_an_error(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("a"), b"."))
    with pytest.raises(RunStoreError):
        asyncio.run(store.write(_ref("a/b"), b"."))


def test_delete_removes_empty_directories_but_keeps_the_run_directory(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("phase_0_EDA/visit_0.pkl"), b"."))
    asyncio.run(store.delete(_ref("phase_0_EDA/visit_0.pkl")))
    run_dir = tmp_path / "checkpoints/run-a"
    assert run_dir.is_dir()  # a running tool server mounts it
    assert list(run_dir.iterdir()) == []
    assert asyncio.run(store.runs(StoreTree.CHECKPOINTS)) == ()


def test_deleting_a_directory_name_is_a_no_op(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("phase_0/visit_0.pkl"), b"."))
    asyncio.run(store.delete(_ref("phase_0")))
    assert asyncio.run(store.read(_ref("phase_0/visit_0.pkl"))) == b"."


def test_reading_a_directory_is_not_found(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("phase_0/visit_0.pkl"), b"."))
    with pytest.raises(EntryNotFoundError):
        asyncio.run(store.read(_ref("phase_0")))


def test_runs_ignores_stray_directories(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("x", run_id="run-b", tree=StoreTree.RECORDS), b"."))
    (tmp_path / "runs/.hidden-not-a-run").mkdir()
    (tmp_path / "runs/empty-run").mkdir()
    (tmp_path / "runs/a-file").write_bytes(b".")
    assert asyncio.run(store.runs(StoreTree.RECORDS)) == ("run-b",)


def test_loader_builds_a_store_on_an_existing_root(tmp_path: Path) -> None:
    store = load({"root": str(tmp_path)})
    assert isinstance(store, FsRunStore)
    assert store.root == tmp_path


def test_loader_refuses_a_missing_root(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        load({"root": str(tmp_path / "missing")})


def test_loader_refuses_unknown_options(tmp_path: Path) -> None:
    with pytest.raises(AdapterOptionsError):
        load({"root": str(tmp_path), "rooot": "typo"})


def test_a_run_directory_that_is_a_link_is_refused(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("summary.json", tree=StoreTree.RECORDS), b"engine only"))
    (tmp_path / "results").mkdir()
    (tmp_path / "results/run-b").symlink_to(tmp_path / "runs/run-a")
    ref = _ref("summary.json", run_id="run-b", tree=StoreTree.ARTIFACTS)
    for attempt in (store.read(ref), store.write(ref, b"x"), store.delete(ref)):
        with pytest.raises(RunStoreError, match="outside its tree"):
            asyncio.run(attempt)
    with pytest.raises(RunStoreError, match="outside its tree"):
        asyncio.run(store.list("run-b", StoreTree.ARTIFACTS))
    assert (tmp_path / "runs/run-a/summary.json").read_bytes() == b"engine only"


def test_a_directory_swapped_for_a_link_after_listing_is_not_followed(tmp_path: Path) -> None:
    """A tool server can swap a directory of its own run for a link while the engine prunes.

    The engine lists the entry, the directory becomes a link to another run's
    records, then the engine deletes the listed name: the delete must not
    reach through the link (review round 2).
    """
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("summary.json", run_id="run-b", tree=StoreTree.RECORDS), b"other"))
    asyncio.run(store.write(_ref("evil/summary.json"), b"bait"))
    listed = asyncio.run(store.list("run-a", StoreTree.CHECKPOINTS))
    assert [r.name for r in listed] == ["evil/summary.json"]
    run_dir = tmp_path / "checkpoints/run-a"
    (run_dir / "evil/summary.json").unlink()
    (run_dir / "evil").rmdir()
    (run_dir / "evil").symlink_to("../../runs/run-b")
    with pytest.raises(RunStoreError, match="outside"):
        asyncio.run(store.delete(listed[0]))
    with pytest.raises(RunStoreError, match="outside"):
        asyncio.run(store.read(listed[0]))
    assert (tmp_path / "runs/run-b/summary.json").read_bytes() == b"other"


def _open_descriptors() -> int:
    return len(os.listdir("/dev/fd"))


def test_no_operation_leaves_a_descriptor_open(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("a/b/c.pkl"), b"."))
    (tmp_path / "checkpoints/run-a/link").symlink_to(tmp_path)

    async def churn() -> None:
        for _ in range(20):
            await store.write(_ref("a/b/c.pkl"), b".")
            await store.read(_ref("a/b/c.pkl"))
            await store.list("run-a", StoreTree.CHECKPOINTS)
            await store.runs(StoreTree.CHECKPOINTS)
            await store.delete(_ref("a/missing"))  # a missing entry
            await store.delete(_ref("a"))  # a directory name
            for ref in (_ref("a"), _ref("missing"), _ref("link")):
                with pytest.raises(RunStoreError):
                    await store.read(ref)
            await store.delete(_ref("a/b/c.pkl"))

    before = _open_descriptors()
    asyncio.run(churn())
    assert _open_descriptors() == before


def test_a_fifo_is_not_an_entry_and_never_blocks_a_read(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("x.pkl"), b"."))
    os.mkfifo(tmp_path / "checkpoints/run-a/pipe.pkl")

    async def go() -> None:
        with pytest.raises(EntryNotFoundError):
            await asyncio.wait_for(store.read(_ref("pipe.pkl")), 5)

    asyncio.run(go())
    assert [r.name for r in asyncio.run(store.list("run-a", StoreTree.CHECKPOINTS))] == ["x.pkl"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
def test_an_unreadable_run_directory_is_still_listed(tmp_path: Path) -> None:
    """Listing it makes the reader of its records fail closed, never treat it as absent."""
    store = FsRunStore(tmp_path)
    for run_id in ("run-a", "run-b"):
        asyncio.run(store.write(_ref("x", run_id=run_id, tree=StoreTree.RECORDS), b"."))
    locked = tmp_path / "runs/run-b"
    locked.chmod(0)
    try:
        assert asyncio.run(store.runs(StoreTree.RECORDS)) == ("run-a", "run-b")
        with pytest.raises(RunStoreError):
            asyncio.run(store.read(_ref("x", run_id="run-b", tree=StoreTree.RECORDS)))
    finally:
        locked.chmod(0o755)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes any directory")
def test_an_os_error_on_the_way_is_a_run_store_error(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("x"), b"."))
    run_dir = tmp_path / "checkpoints/run-a"
    run_dir.chmod(0o500)
    try:
        with pytest.raises(RunStoreError, match="could not create"):
            asyncio.run(store.write(_ref("newdir/f"), b"."))
    finally:
        run_dir.chmod(0o755)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
def test_an_unreadable_subdirectory_fails_the_listing(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    asyncio.run(store.write(_ref("phase_0_A/visit_0.pkl"), b"."))
    locked = tmp_path / "checkpoints/run-a/phase_0_A"
    locked.chmod(0)
    try:
        with pytest.raises(RunStoreError):
            asyncio.run(store.list("run-a", StoreTree.CHECKPOINTS))
        assert asyncio.run(store.runs(StoreTree.CHECKPOINTS)) == ("run-a",)
    finally:
        locked.chmod(0o755)
