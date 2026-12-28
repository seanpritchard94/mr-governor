"""The JSONL store: durability, restarts, torn and corrupt lines, OS errors, ranking."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from governor_core.ports.memory import (
    MEMORY_PORT,
    MemoryItem,
    MemoryQuery,
    MemoryUnavailableError,
    NullMemoryStore,
)
from governor_core.registry import AdapterOptionsError, Registry
from governor_memory_fs import FsMemoryStore, StoreCorruptError
from governor_memory_fs.store import ITEMS_FILE, item_id


def item(content: str, key: str, *, scope: str = "ds:a", kind: str = "lesson") -> MemoryItem:
    return MemoryItem(
        scope=scope,
        kind=kind,
        content=content,
        idempotency_key=key,
        evidence={"phase": "Cleaning"},
        source_hash="c0ffee",
    )


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 27, 12, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


def test_an_item_survives_a_new_store_on_the_same_root(tmp_path: Path) -> None:
    first = FsMemoryStore(tmp_path, clock=Clock())
    stored = asyncio.run(first.add(item("age uses '?' as a null marker", "run-1/EDA/1")))

    reopened = FsMemoryStore(tmp_path)
    hits = asyncio.run(reopened.search(MemoryQuery(scope="ds:a", text="null marker")))
    assert [h.id for h in hits] == [stored]
    assert hits[0].item == item("age uses '?' as a null marker", "run-1/EDA/1")
    # Idempotency holds across restarts too.
    assert asyncio.run(reopened.add(item("other text", "run-1/EDA/1"))) == stored
    assert len((tmp_path / ITEMS_FILE).read_text().splitlines()) == 1


def test_the_id_comes_from_the_idempotency_key(tmp_path: Path) -> None:
    store = FsMemoryStore(tmp_path)
    assert asyncio.run(store.add(item("x", "run-1/EDA/7"))) == item_id("run-1/EDA/7")


def test_a_torn_last_line_is_cut_and_the_next_write_starts_fresh(tmp_path: Path) -> None:
    store = FsMemoryStore(tmp_path)
    asyncio.run(store.add(item("kept", "k1")))
    path = tmp_path / ITEMS_FILE
    with path.open("ab") as handle:
        handle.write(b'{"id": "mem-torn", "stored_')

    reopened = FsMemoryStore(tmp_path)
    asyncio.run(reopened.add(item("after the crash", "k2")))
    lines = path.read_text().splitlines()
    assert [json.loads(line)["item"]["idempotency_key"] for line in lines] == ["k1", "k2"]


def test_a_file_that_is_only_a_torn_line_is_emptied(tmp_path: Path) -> None:
    (tmp_path / ITEMS_FILE).write_bytes(b'{"id": "mem-')
    store = FsMemoryStore(tmp_path)
    assert asyncio.run(store.search(MemoryQuery(scope="ds:a", text="x"))) == ()
    assert (tmp_path / ITEMS_FILE).read_bytes() == b""


def test_a_bad_line_in_the_middle_refuses_every_call(tmp_path: Path) -> None:
    store = FsMemoryStore(tmp_path)
    asyncio.run(store.add(item("one", "k1")))
    path = tmp_path / ITEMS_FILE
    path.write_text("not json\n" + path.read_text())

    reopened = FsMemoryStore(tmp_path)
    with pytest.raises(StoreCorruptError, match="line 1"):
        asyncio.run(reopened.search(MemoryQuery(scope="ds:a", text="one")))
    with pytest.raises(MemoryUnavailableError):
        asyncio.run(reopened.add(item("two", "k2")))


def test_a_write_that_fails_is_unavailable_and_not_indexed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FsMemoryStore(tmp_path)

    def full(self: FsMemoryStore, line: bytes) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(FsMemoryStore, "_append", full)
    with pytest.raises(MemoryUnavailableError, match="No space left"):
        asyncio.run(store.add(item("lost", "k1")))
    monkeypatch.undo()
    assert asyncio.run(store.search(MemoryQuery(scope="ds:a", text="lost"))) == ()
    # The outbox retries, and the retry stores it.
    asyncio.run(store.add(item("lost", "k1")))
    assert len(asyncio.run(store.search(MemoryQuery(scope="ds:a", text="lost")))) == 1


def test_an_unreadable_file_is_unavailable(tmp_path: Path) -> None:
    (tmp_path / ITEMS_FILE).mkdir()  # a directory where the file should be
    store = FsMemoryStore(tmp_path)
    with pytest.raises(MemoryUnavailableError):
        asyncio.run(store.search(MemoryQuery(scope="ds:a", text="x")))


def test_ranking_is_by_shared_words_then_newest_first(tmp_path: Path) -> None:
    store = FsMemoryStore(tmp_path, clock=Clock())

    async def go() -> list[str]:
        await store.add(item("scaling helps the linear model", "old"))
        await store.add(item("resampling broke stacking", "unrelated"))
        await store.add(item("scaling helps", "new"))
        await store.add(item("scaling helps the linear model a lot", "best-new"))
        hits = await store.search(MemoryQuery(scope="ds:a", text="scaling linear model", k=4))
        return [h.item.idempotency_key for h in hits]

    assert asyncio.run(go()) == ["best-new", "old", "new", "unrelated"]


def test_the_loader_builds_the_store_on_an_existing_root(tmp_path: Path) -> None:
    store = Registry(MEMORY_PORT).create("fs", {"root": str(tmp_path)})
    assert isinstance(store, FsMemoryStore)
    assert store.path == tmp_path / ITEMS_FILE


def test_a_missing_root_falls_back_to_the_null_store(tmp_path: Path) -> None:
    resolution = Registry(MEMORY_PORT).resolve("fs", {"root": str(tmp_path / "missing")})
    assert resolution.degraded
    assert isinstance(resolution.instance, NullMemoryStore)


def test_unknown_options_are_refused(tmp_path: Path) -> None:
    with pytest.raises(AdapterOptionsError):
        Registry(MEMORY_PORT).create("fs", {"root": str(tmp_path), "nope": 1})
