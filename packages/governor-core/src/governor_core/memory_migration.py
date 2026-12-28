"""Moving memory from one ``MemoryStore`` to another (architecture 7.5, plan 4.5).

:class:`CompositeMemoryStore` is a ``MemoryStore`` over two stores (Composite):
the *primary*, which already holds the memory (the filesystem store), and the
*secondary* it moves to (Mem0). During the migration:

- **Every write goes to both**, primary first. A write is acknowledged only
  when both stored it; if either fails, the error goes back to the caller,
  so the engine's outbox keeps the item and retries, which stays the only
  retry loop (plan 4.1). The retry is safe: every store is idempotent by
  key, so the store that already has the item answers with its id.
- **Reads go to one store** (``read_from``, the primary by default), and to
  the other if that one is unavailable, so recall works with either store
  down. Memory fails open: a recall that neither store can answer raises,
  and memory-service answers with an error the caller treats as no memory.
- **Existing items are copied once.** :meth:`CompositeMemoryStore.copy_existing`
  writes everything the primary holds (a :class:`~governor_core.ports.memory.MemoryExport`)
  to the secondary. Each write is idempotent, so a copy that stopped half
  way, or one run again after a restart, writes only the items still
  missing. :func:`copy_until_done` retries it until it completes.

Ids agree across stores: every store derives an item's id from its
idempotency key (:func:`~governor_core.ports.memory.item_id`), and the
contract suite checks it.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum

from governor_core.ports.memory import (
    MemoryExport,
    MemoryHit,
    MemoryItem,
    MemoryQuery,
    MemoryStore,
    MemoryStoreDownError,
    MemoryUnavailableError,
)

__all__ = ["CompositeMemoryStore", "CopyReport", "ReadFrom", "copy_until_done"]

_log = logging.getLogger(__name__)


class ReadFrom(StrEnum):
    """Which store a :class:`CompositeMemoryStore` reads first."""

    PRIMARY = "primary"
    SECONDARY = "secondary"


@dataclass(frozen=True, slots=True)
class CopyReport:
    items: int
    """How many items the primary held, each now in the secondary too."""


class CompositeMemoryStore:
    """Writes to both stores, reads from one (see the module docstring)."""

    def __init__(
        self,
        primary: MemoryStore,
        secondary: MemoryStore,
        *,
        read_from: ReadFrom = ReadFrom.PRIMARY,
        log: logging.Logger = _log,
    ) -> None:
        self._primary = primary
        self._secondary = secondary
        self._read_from = read_from
        self._log = log

    @property
    def primary(self) -> MemoryStore:
        return self._primary

    @property
    def secondary(self) -> MemoryStore:
        return self._secondary

    async def add(self, item: MemoryItem) -> str:
        stored = await self._primary.add(item)
        await self._secondary.add(item)
        return stored

    async def search(self, query: MemoryQuery) -> tuple[MemoryHit, ...]:
        first, second = (
            (self._primary, self._secondary)
            if self._read_from is ReadFrom.PRIMARY
            else (self._secondary, self._primary)
        )
        try:
            return await first.search(query)
        except MemoryUnavailableError as exc:
            self._log.warning("memory recall falls back to the other store: %s", exc)
            return await second.search(query)

    async def copy_existing(self) -> CopyReport:
        """Write every item the primary holds to the secondary (idempotent). Every
        item is tried, unless the secondary is down (:class:`MemoryStoreDownError`),
        which ends the pass at once; if any item failed,
        :class:`MemoryUnavailableError` says how many."""
        if not isinstance(self._primary, MemoryExport):
            raise TypeError(f"{type(self._primary).__name__} cannot export its items")
        items = await self._primary.export()
        failed: list[MemoryUnavailableError] = []
        for item in items:
            # One item the secondary refuses must not keep the rest from moving.
            try:
                await self._secondary.add(item)
            except MemoryStoreDownError:
                raise  # the store is down: the rest would only wait out timeouts
            except MemoryUnavailableError as exc:
                failed.append(exc)
        if failed:
            raise MemoryUnavailableError(
                f"{len(failed)} of {len(items)} items did not reach the new store "
                f"(the first: {failed[0]})"
            )
        return CopyReport(items=len(items))


async def copy_until_done(
    store: CompositeMemoryStore,
    *,
    sleep: Callable[[float], Awaitable[object]],
    retry_after: float = 30.0,
    log: logging.Logger = _log,
) -> CopyReport:
    """Run :meth:`CompositeMemoryStore.copy_existing` until it completes, waiting
    ``retry_after`` seconds after each attempt that a store was unavailable for.
    Any other error is a bug and propagates."""
    while True:
        try:
            report = await store.copy_existing()
        except MemoryUnavailableError as exc:
            log.warning("copying memory to the new store failed, retrying: %s", exc)
            await sleep(retry_after)
            continue
        log.info("memory copy complete: %d items in both stores", report.items)
        return report
