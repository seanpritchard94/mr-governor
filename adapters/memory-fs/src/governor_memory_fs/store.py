"""``FsMemoryStore``: learned items as JSON lines in one file (architecture 7.5, plan 4.1).

The store keeps ``<root>/items.jsonl``, one record per line::

    {"id": "mem-...", "stored_at": "2026-12-27T12:00:00Z", "item": {...MemoryItem...}}

and an index of it in memory, read on first use. A write appends one line,
flushes it and syncs the file before it returns, so an acknowledged item
survives a crash (memory-service writes synchronously and the engine's
outbox is the only retry loop). Any OS error is a
:class:`~governor_core.ports.memory.MemoryUnavailableError`, so the caller
answers with an error and the outbox tries again later.

- **Idempotency.** An item's id is derived from its idempotency key (the
  core's ``item_id``, as in every store), and a
  second write with the same key returns the first id without writing.
- **A torn last line** (a crash mid-append) is cut off when the file is
  read, so the next append starts on a fresh line. A bad line anywhere else
  is :class:`StoreCorruptError`: the store then refuses every call until a
  person repairs the file, rather than guessing which items it holds.
- **Search** ranks the scope's items by the share of the query's words each
  one contains, newest first among equals. A store with semantic search
  (Mem0, 4.5) replaces it; the contract only fixes scope, kinds and ``k``.
- **Export** hands over every item, oldest first, for the one-time copy into
  Mem0 during the migration (``MemoryExport``, plan 4.5).

One process owns the file: memory-service is its only writer.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from governor_core.budget import utc_now
from governor_core.ports.memory import (
    MemoryHit,
    MemoryItem,
    MemoryQuery,
    MemoryUnavailableError,
    item_id,
)

__all__ = ["ITEMS_FILE", "FsMemoryStore", "StoreCorruptError", "item_id"]

ITEMS_FILE = "items.jsonl"

_WORD = re.compile(r"\w+")


class StoreCorruptError(MemoryUnavailableError):
    """A line of the store's file, other than a torn last one, cannot be read."""


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    stored_at: AwareDatetime
    item: MemoryItem


@dataclass(frozen=True, slots=True)
class _Indexed:
    record: _Record
    words: frozenset[str]


def _words(text: str) -> frozenset[str]:
    return frozenset(w.casefold() for w in _WORD.findall(text))


class FsMemoryStore:
    """A ``MemoryStore`` on ``root/items.jsonl``."""

    def __init__(self, root: Path, *, clock: Callable[[], datetime] = utc_now) -> None:
        self._path = root / ITEMS_FILE
        self._clock = clock
        self._lock = asyncio.Lock()
        self._items: dict[str, _Indexed] | None = None
        """The index, by id, in file order. ``None`` until read (and after a failed write)."""

    @property
    def path(self) -> Path:
        return self._path

    async def add(self, item: MemoryItem) -> str:
        new_id = item_id(item.idempotency_key)
        async with self._lock:
            items = await self._index()
            if new_id in items:
                return new_id
            record = _Record(id=new_id, stored_at=self._clock(), item=item)
            line = record.model_dump_json() + "\n"
            try:
                await asyncio.to_thread(self._append, line.encode())
            except OSError as exc:
                # A part of the line may have reached the file: read it again
                # (and cut the torn line) before the next call.
                self._items = None
                raise MemoryUnavailableError(f"could not write to {self._path}: {exc}") from exc
            items[new_id] = _Indexed(record, _words(item.content))
            return new_id

    async def search(self, query: MemoryQuery) -> tuple[MemoryHit, ...]:
        async with self._lock:
            items = await self._index()
        wanted = _words(query.text)
        ranked: list[tuple[float, int, _Indexed]] = []
        for position, entry in enumerate(items.values()):
            item = entry.record.item
            if item.scope != query.scope or (query.kinds and item.kind not in query.kinds):
                continue
            score = len(wanted & entry.words) / len(wanted) if wanted else 0.0
            ranked.append((score, position, entry))
        # Best first; among equal scores, the newest (latest in the file) first.
        ranked.sort(key=lambda r: (-r[0], -r[1]))
        return tuple(
            MemoryHit(id=entry.record.id, item=entry.record.item, score=score)
            for score, _, entry in ranked[: query.k]
        )

    async def export(self) -> tuple[MemoryItem, ...]:
        async with self._lock:
            items = await self._index()
            return tuple(entry.record.item for entry in items.values())

    # ----- the file -----------------------------------------------------------------

    async def _index(self) -> dict[str, _Indexed]:
        if self._items is None:
            try:
                self._items = await asyncio.to_thread(self._read)
            except OSError as exc:
                raise MemoryUnavailableError(f"could not read {self._path}: {exc}") from exc
        return self._items

    def _read(self) -> dict[str, _Indexed]:
        try:
            data = self._path.read_bytes()
        except FileNotFoundError:
            return {}
        complete, _, torn = data.rpartition(b"\n")
        if torn:
            # A crash mid-append left a line without its newline: cut it, so
            # the next append does not join it.
            with self._path.open("r+b") as handle:
                handle.truncate(len(complete) + 1 if complete else 0)
                handle.flush()
                os.fsync(handle.fileno())
        items: dict[str, _Indexed] = {}
        for number, raw in enumerate(complete.split(b"\n") if complete else [], start=1):
            try:
                record = _Record.model_validate(json.loads(raw))
            except (ValueError, ValidationError) as exc:
                raise StoreCorruptError(
                    f"{self._path} line {number} is not a record: {exc}"
                ) from exc
            items[record.id] = _Indexed(record, _words(record.item.content))
        return items

    def _append(self, line: bytes) -> None:
        with self._path.open("ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
