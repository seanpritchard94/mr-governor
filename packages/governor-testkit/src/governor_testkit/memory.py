"""An in-memory ``MemoryStore`` that really stores, for tests of memory callers.

The core's :class:`~governor_core.ports.memory.NullMemoryStore` refuses
writes, so it cannot stand in for a working store. This one keeps items in
a dict, honours idempotency keys and scopes, and ranks hits by how many
query words an item's content shares. The reference adapter (filesystem
JSONL, Phase 4) and Mem0 run the same contract suite.
"""

from __future__ import annotations

import re

from governor_core.ports.memory import (
    MemoryHit,
    MemoryItem,
    MemoryQuery,
    MemoryUnavailableError,
    item_id,
)

__all__ = ["InMemoryMemoryStore"]

_WORD = re.compile(r"\w+")


def _words(text: str) -> set[str]:
    return {w.casefold() for w in _WORD.findall(text)}


class InMemoryMemoryStore:
    """Stores items in memory. Set :attr:`available` to ``False`` to make every call fail."""

    def __init__(self) -> None:
        self._items: dict[str, MemoryItem] = {}
        self._by_key: dict[str, str] = {}
        self.available = True

    async def add(self, item: MemoryItem) -> str:
        if not self.available:
            raise MemoryUnavailableError("the in-memory store is marked unavailable")
        existing = self._by_key.get(item.idempotency_key)
        if existing is not None:
            return existing
        new_id = item_id(item.idempotency_key)
        self._items[new_id] = item
        self._by_key[item.idempotency_key] = new_id
        return new_id

    async def search(self, query: MemoryQuery) -> tuple[MemoryHit, ...]:
        if not self.available:
            raise MemoryUnavailableError("the in-memory store is marked unavailable")
        wanted = _words(query.text)
        hits: list[MemoryHit] = []
        for stored_id, item in self._items.items():
            if item.scope != query.scope or (query.kinds and item.kind not in query.kinds):
                continue
            shared = len(wanted & _words(item.content))
            score = shared / len(wanted) if wanted else 0.0
            hits.append(MemoryHit(id=stored_id, item=item, score=score))
        # Best first; ties keep insertion order (sorted is stable).
        hits.sort(key=lambda hit: -(hit.score or 0.0))
        return tuple(hits[: query.k])

    async def export(self) -> tuple[MemoryItem, ...]:
        """Every item, oldest first (``MemoryExport``, for migration tests)."""
        return tuple(self._items.values())

    @property
    def items(self) -> dict[str, MemoryItem]:
        return dict(self._items)
