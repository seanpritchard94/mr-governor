"""The ``MemoryStore`` port: store and search learned items, inside memory-service.

Agents and the engine never see this port: they reach memory through the
gateway, as MCP tools (architecture 7.5). The service takes the scope from
the forwarded token's ``mem_scope``, never from the caller.

Memory fails open, with one twist. :class:`NullMemoryStore` recalls nothing,
but it *refuses* writes with :class:`MemoryUnavailableError` rather than
pretending to store them. The service then returns an error, and the
engine's outbox keeps the item and retries later, so a misconfigured store
loses no memory (architecture 7.5, "Write path").

Item ids are derived from idempotency keys (:func:`item_id`), the same in
every store, so one item has one id whichever backend holds it, and a
``CompositeMemoryStore`` (``governor_core.memory_migration``) can write
to two stores and get one answer.
"""

from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

from pydantic import Field, PositiveInt

from governor_core.fail_mode import FailMode
from governor_core.registry import Port
from governor_core.types.base import FrozenModel
from governor_core.types.json import JsonObject

__all__ = [
    "MEMORY_PORT",
    "MemoryExport",
    "MemoryHit",
    "MemoryItem",
    "MemoryQuery",
    "MemoryStoreDownError",
    "MemoryStore",
    "MemoryUnavailableError",
    "NullMemoryStore",
    "item_id",
]


def item_id(idempotency_key: str) -> str:
    """The id of the item written with ``idempotency_key``: the same key, the same id,
    in every store."""
    return "mem-" + hashlib.sha256(idempotency_key.encode()).hexdigest()[:24]


class MemoryItem(FrozenModel):
    """One learned item, already redacted (G5). ``idempotency_key`` makes
    redelivery safe (``run_id/phase/seq``)."""

    scope: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    content: str = Field(min_length=1)
    evidence: JsonObject = Field(default_factory=dict)
    idempotency_key: str = Field(min_length=1)
    source_hash: str | None = None
    """The content hash of the dataset (or other input) the item came from."""


class MemoryQuery(FrozenModel):
    scope: str = Field(min_length=1)
    text: str
    kinds: frozenset[str] = frozenset()
    """Only these kinds; empty means every kind."""
    k: PositiveInt = 5


class MemoryHit(FrozenModel):
    id: str
    item: MemoryItem
    score: float | None = None


class MemoryUnavailableError(Exception):
    """The backing store cannot take the request now. The caller may retry later."""


class MemoryStoreDownError(MemoryUnavailableError):
    """The store cannot be reached at all (a refused connection, a timeout), as
    opposed to refusing one request: a batch such as a migration's copy stops at
    the first one instead of waiting it out item by item."""


@runtime_checkable
class MemoryStore(Protocol):
    async def add(self, item: MemoryItem) -> str:
        """Store ``item`` synchronously and return its id. Adding the same
        ``idempotency_key`` twice returns the first id."""
        ...

    async def search(self, query: MemoryQuery) -> tuple[MemoryHit, ...]: ...


@runtime_checkable
class MemoryExport(Protocol):
    """A store that can hand over everything it holds, for a one-time copy into
    another store during a migration (plan 4.5). Kept apart from
    :class:`MemoryStore`, which callers use, because only a migration needs it."""

    async def export(self) -> tuple[MemoryItem, ...]:
        """Every stored item, oldest first."""
        ...


class NullMemoryStore:
    """Recalls nothing and refuses writes (see the module docstring)."""

    async def add(self, item: MemoryItem) -> str:
        raise MemoryUnavailableError("no memory store is configured")

    async def search(self, query: MemoryQuery) -> tuple[MemoryHit, ...]:
        return ()


MEMORY_PORT = Port[MemoryStore](name="memory", fail_mode=FailMode.OPEN, null=NullMemoryStore)
