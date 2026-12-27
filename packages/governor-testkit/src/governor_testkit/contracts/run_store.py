"""The ``RunStore`` contract: named entries per run and tree, isolated by run."""

from __future__ import annotations

import pytest

from governor_core.ports.run_store import (
    EntryNotFoundError,
    RunStore,
    RunStoreReader,
    StoredRef,
    StoreTree,
)
from governor_testkit.contracts._support import run

__all__ = ["RunStoreContract"]


def _ref(name: str, *, run_id: str = "run-a", tree: StoreTree = StoreTree.ARTIFACTS) -> StoredRef:
    return StoredRef(run_id=run_id, tree=tree, name=name)


class RunStoreContract:
    @pytest.fixture
    def run_store(self) -> RunStore:
        """An empty store."""
        raise NotImplementedError("override run_store")

    def test_satisfies_the_protocols(self, run_store: RunStore) -> None:
        assert isinstance(run_store, RunStore)
        assert isinstance(run_store, RunStoreReader)

    def test_write_then_read(self, run_store: RunStore) -> None:
        async def go() -> bytes:
            await run_store.write(_ref("oof/model-1.parquet"), b"\x00\x01data")
            return await run_store.read(_ref("oof/model-1.parquet"))

        assert run(go()) == b"\x00\x01data"

    def test_write_replaces(self, run_store: RunStore) -> None:
        async def go() -> bytes:
            await run_store.write(_ref("summary.json"), b"old")
            await run_store.write(_ref("summary.json"), b"new")
            return await run_store.read(_ref("summary.json"))

        assert run(go()) == b"new"

    def test_reading_a_missing_entry_raises(self, run_store: RunStore) -> None:
        with pytest.raises(EntryNotFoundError):
            run(run_store.read(_ref("missing")))

    def test_an_empty_entry_is_stored(self, run_store: RunStore) -> None:
        async def go() -> bytes:
            await run_store.write(_ref("empty"), b"")
            return await run_store.read(_ref("empty"))

        assert run(go()) == b""

    def test_runs_and_trees_are_isolated(self, run_store: RunStore) -> None:
        async def go() -> None:
            await run_store.write(_ref("x", run_id="run-a"), b"a")
            await run_store.write(_ref("x", run_id="run-b"), b"b")
            await run_store.write(_ref("x", run_id="run-a", tree=StoreTree.RECORDS), b"r")
            assert await run_store.read(_ref("x", run_id="run-a")) == b"a"
            assert await run_store.read(_ref("x", run_id="run-b")) == b"b"
            assert await run_store.read(_ref("x", run_id="run-a", tree=StoreTree.RECORDS)) == b"r"
            with pytest.raises(EntryNotFoundError):
                await run_store.read(_ref("x", run_id="run-a", tree=StoreTree.CHECKPOINTS))

        run(go())

    def test_list_is_sorted_and_filtered(self, run_store: RunStore) -> None:
        async def go() -> None:
            for name in ("b/2", "a/1", "b/1", "c"):
                await run_store.write(_ref(name), b".")
            await run_store.write(_ref("b/9", run_id="run-b"), b".")
            await run_store.write(_ref("b/8", tree=StoreTree.CHECKPOINTS), b".")
            everything = await run_store.list("run-a", StoreTree.ARTIFACTS)
            assert [r.name for r in everything] == ["a/1", "b/1", "b/2", "c"]
            assert all(r.run_id == "run-a" and r.tree is StoreTree.ARTIFACTS for r in everything)
            under_b = await run_store.list("run-a", StoreTree.ARTIFACTS, "b/")
            assert [r.name for r in under_b] == ["b/1", "b/2"]
            assert await run_store.list("run-z", StoreTree.ARTIFACTS) == ()

        run(go())

    def test_runs_lists_the_runs_of_one_tree(self, run_store: RunStore) -> None:
        async def go() -> None:
            assert await run_store.runs(StoreTree.RECORDS) == ()
            await run_store.write(_ref("x", run_id="run-b", tree=StoreTree.RECORDS), b".")
            await run_store.write(_ref("y", run_id="run-a", tree=StoreTree.RECORDS), b".")
            await run_store.write(_ref("z", run_id="run-a", tree=StoreTree.RECORDS), b".")
            await run_store.write(_ref("x", run_id="run-c"), b".")
            assert await run_store.runs(StoreTree.RECORDS) == ("run-a", "run-b")
            assert await run_store.runs(StoreTree.ARTIFACTS) == ("run-c",)

        run(go())
