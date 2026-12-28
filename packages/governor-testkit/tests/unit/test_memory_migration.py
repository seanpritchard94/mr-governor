"""The core's CompositeMemoryStore and copy (plan 4.5), over the testkit's in-memory stores.

The core cannot import the testkit, so these tests of core code live here.
"""

from __future__ import annotations

import asyncio

import pytest

from governor_core.memory_migration import (
    CompositeMemoryStore,
    CopyReport,
    ReadFrom,
    copy_until_done,
)
from governor_core.ports.memory import (
    MemoryHit,
    MemoryItem,
    MemoryQuery,
    MemoryUnavailableError,
    item_id,
)
from governor_testkit.memory import InMemoryMemoryStore


def item(content: str, key: str) -> MemoryItem:
    return MemoryItem(scope="ds:a", kind="lesson", content=content, idempotency_key=key)


QUERY = MemoryQuery(scope="ds:a", text="scaling")


def stores() -> tuple[InMemoryMemoryStore, InMemoryMemoryStore]:
    return InMemoryMemoryStore(), InMemoryMemoryStore()


def test_a_write_goes_to_both_stores_with_one_id() -> None:
    fs, mem0 = stores()
    composite = CompositeMemoryStore(fs, mem0)
    assert asyncio.run(composite.add(item("scaling helps", "k1"))) == item_id("k1")
    assert list(fs.items) == list(mem0.items) == [item_id("k1")]


def test_a_write_the_secondary_misses_is_an_error_and_its_retry_completes_it() -> None:
    fs, mem0 = stores()
    composite = CompositeMemoryStore(fs, mem0)
    mem0.available = False
    with pytest.raises(MemoryUnavailableError):
        asyncio.run(composite.add(item("scaling helps", "k1")))
    # The primary has it, so recall already finds it; the outbox retries the write.
    assert list(fs.items) == [item_id("k1")] and mem0.items == {}
    mem0.available = True
    assert asyncio.run(composite.add(item("scaling helps", "k1"))) == item_id("k1")
    assert list(fs.items) == list(mem0.items) == [item_id("k1")]


def test_a_write_the_primary_refuses_never_reaches_the_secondary() -> None:
    fs, mem0 = stores()
    fs.available = False
    with pytest.raises(MemoryUnavailableError):
        asyncio.run(CompositeMemoryStore(fs, mem0).add(item("scaling helps", "k1")))
    assert mem0.items == {}


def _keys(hits: tuple[MemoryHit, ...]) -> list[str]:
    return [h.item.idempotency_key for h in hits]


@pytest.mark.parametrize("read_from", list(ReadFrom))
def test_recall_reads_one_store_and_falls_back_to_the_other(read_from: ReadFrom) -> None:
    fs, mem0 = stores()
    asyncio.run(fs.add(item("scaling helps", "in-fs")))
    asyncio.run(mem0.add(item("scaling helps", "in-mem0")))
    composite = CompositeMemoryStore(fs, mem0, read_from=read_from)
    preferred, other = (fs, mem0) if read_from is ReadFrom.PRIMARY else (mem0, fs)
    own, fallback = ("in-fs", "in-mem0") if read_from is ReadFrom.PRIMARY else ("in-mem0", "in-fs")

    assert _keys(asyncio.run(composite.search(QUERY))) == [own]
    preferred.available = False
    assert _keys(asyncio.run(composite.search(QUERY))) == [fallback]
    other.available = False
    with pytest.raises(MemoryUnavailableError):
        asyncio.run(composite.search(QUERY))


def test_existing_items_are_copied_once() -> None:
    fs, mem0 = stores()
    for n in range(3):
        asyncio.run(fs.add(item(f"note {n}", f"k{n}")))
    composite = CompositeMemoryStore(fs, mem0)
    assert asyncio.run(composite.copy_existing()) == CopyReport(items=3)
    assert asyncio.run(composite.copy_existing()) == CopyReport(items=3)
    assert mem0.items == fs.items


def test_the_copy_retries_until_the_secondary_takes_it() -> None:
    fs, mem0 = stores()
    asyncio.run(fs.add(item("scaling helps", "k1")))
    mem0.available = False
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 2:
            mem0.available = True

    report = asyncio.run(
        copy_until_done(CompositeMemoryStore(fs, mem0), sleep=sleep, retry_after=7.0)
    )
    assert report == CopyReport(items=1)
    assert waits == [7.0, 7.0]
    assert mem0.items == fs.items


def test_a_primary_that_cannot_export_cannot_be_copied() -> None:
    class SearchOnly:
        async def add(self, item: MemoryItem) -> str:
            return item_id(item.idempotency_key)

        async def search(self, query: MemoryQuery) -> tuple[MemoryHit, ...]:
            return ()

    with pytest.raises(TypeError, match="cannot export"):
        asyncio.run(CompositeMemoryStore(SearchOnly(), InMemoryMemoryStore()).copy_existing())


def test_one_refused_item_does_not_keep_the_rest_from_being_copied() -> None:
    class RefusesOne(InMemoryMemoryStore):
        async def add(self, item: MemoryItem) -> str:
            if item.idempotency_key == "k1":
                raise MemoryUnavailableError("Mem0 rejects this one")
            return await super().add(item)

    fs, mem0 = InMemoryMemoryStore(), RefusesOne()
    for n in range(3):
        asyncio.run(fs.add(item(f"note {n}", f"k{n}")))
    with pytest.raises(MemoryUnavailableError, match="1 of 3 items"):
        asyncio.run(CompositeMemoryStore(fs, mem0).copy_existing())
    assert [i.idempotency_key for i in mem0.items.values()] == ["k0", "k2"]


def test_a_secondary_that_is_down_ends_the_pass_at_once() -> None:
    from governor_core.ports.memory import MemoryStoreDownError

    tried: list[str] = []

    class Down(InMemoryMemoryStore):
        async def add(self, item: MemoryItem) -> str:
            tried.append(item.idempotency_key)
            raise MemoryStoreDownError("connection refused")

    fs = InMemoryMemoryStore()
    for n in range(3):
        asyncio.run(fs.add(item(f"note {n}", f"k{n}")))
    with pytest.raises(MemoryStoreDownError):
        asyncio.run(CompositeMemoryStore(fs, Down()).copy_existing())
    assert tried == ["k0"]
