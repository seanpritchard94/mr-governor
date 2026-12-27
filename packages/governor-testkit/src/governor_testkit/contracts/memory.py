"""The ``MemoryStore`` contracts.

A store that stores runs :class:`MemoryStoreContract`: it must honour
idempotency keys, scopes, kinds and ``k``. The null store, which recalls
nothing and refuses every write with ``MemoryUnavailableError`` (so the
engine's outbox keeps the item), runs :class:`RefusingMemoryStoreContract`.
"""

from __future__ import annotations

import pytest

from governor_core.ports.memory import (
    MemoryHit,
    MemoryItem,
    MemoryQuery,
    MemoryStore,
    MemoryUnavailableError,
)
from governor_testkit.contracts._support import run

__all__ = ["MemoryStoreContract", "RefusingMemoryStoreContract", "memory_item"]


def memory_item(
    content: str, *, key: str, scope: str = "contract:a", kind: str = "lesson"
) -> MemoryItem:
    return MemoryItem(scope=scope, kind=kind, content=content, idempotency_key=key)


class _Common:
    @pytest.fixture
    def memory_store(self) -> MemoryStore:
        """An empty store."""
        raise NotImplementedError("override memory_store")

    def test_satisfies_the_protocol(self, memory_store: MemoryStore) -> None:
        assert isinstance(memory_store, MemoryStore)

    def test_search_of_an_empty_store_finds_nothing(self, memory_store: MemoryStore) -> None:
        assert run(memory_store.search(MemoryQuery(scope="contract:a", text="anything"))) == ()


class RefusingMemoryStoreContract(_Common):
    def test_a_write_is_refused(self, memory_store: MemoryStore) -> None:
        with pytest.raises(MemoryUnavailableError):
            run(memory_store.add(memory_item("target leakage", key="run-1/Cleaning/1")))


class MemoryStoreContract(_Common):
    def test_a_write_is_stored(self, memory_store: MemoryStore) -> None:
        item = memory_item("target leakage in column id", key="run-1/Cleaning/1")

        async def go() -> tuple[str, tuple[MemoryHit, ...]]:
            item_id = await memory_store.add(item)
            return item_id, await memory_store.search(
                MemoryQuery(scope="contract:a", text="leakage")
            )

        item_id, hits = run(go())
        assert item_id
        assert [h.id for h in hits] == [item_id]
        assert hits[0].item == item

    def test_the_same_idempotency_key_returns_the_first_id(self, memory_store: MemoryStore) -> None:
        async def go() -> tuple[str, str, int]:
            first = await memory_store.add(memory_item("first", key="run-1/EDA/1"))
            again = await memory_store.add(memory_item("first", key="run-1/EDA/1"))
            hits = await memory_store.search(MemoryQuery(scope="contract:a", text="first"))
            return first, again, len(hits)

        first, again, count = run(go())
        assert first == again
        assert count == 1

    def test_search_stays_in_its_scope_and_kinds(self, memory_store: MemoryStore) -> None:
        async def go() -> tuple[set[str], set[str]]:
            await memory_store.add(memory_item("scaling helps", key="k1"))
            await memory_store.add(memory_item("scaling helps", key="k2", scope="contract:b"))
            await memory_store.add(memory_item("scaling helps", key="k3", kind="warning"))
            scoped = await memory_store.search(MemoryQuery(scope="contract:a", text="scaling"))
            kinds = await memory_store.search(
                MemoryQuery(scope="contract:a", text="scaling", kinds=frozenset({"warning"}))
            )
            return {h.item.idempotency_key for h in scoped}, {h.item.idempotency_key for h in kinds}

        scoped, kinds = run(go())
        assert scoped == {"k1", "k3"}
        assert kinds == {"k3"}

    def test_search_returns_at_most_k(self, memory_store: MemoryStore) -> None:
        async def go() -> int:
            for n in range(4):
                await memory_store.add(memory_item(f"note {n} about scaling", key=f"k{n}"))
            hits = await memory_store.search(MemoryQuery(scope="contract:a", text="scaling", k=2))
            return len(hits)

        assert run(go()) == 2
