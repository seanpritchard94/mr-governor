"""The engine's memory outbox in SQLite, on the engine's own volume (architecture 7.5, plan 4.3).

One table, one row per idempotency key. Each item is stored as its JSON
(``OutboxItem``), beside the columns the publisher selects on (state, next
attempt, creation time). Every call opens its own connection in a worker
thread, so the event loop never blocks on the disk, and commits before it
returns: an item the engine has added survives a crash of the engine. The
database runs in WAL mode with ``synchronous=FULL``.

``INSERT OR IGNORE`` keeps the first item stored under a key, so a replay
of the same fact changes nothing; settling only touches a pending row, so
a delivered item is never sent or settled again.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from governor_core.engine.outbox import (
    OutboxEntry,
    OutboxError,
    OutboxItem,
    OutboxState,
)
from governor_core.types.json import JsonObject

__all__ = ["SqliteOutbox"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS outbox (
    key TEXT PRIMARY KEY,
    item TEXT NOT NULL,
    state TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    next_attempt_at TEXT NOT NULL,
    last_error TEXT,
    result TEXT,
    settled_at TEXT
);
CREATE INDEX IF NOT EXISTS outbox_due ON outbox (state, next_attempt_at, created_at);
"""

_COLUMNS = "key, item, state, attempts, next_attempt_at, last_error, result, settled_at"


def _ts(value: datetime) -> str:
    # One fixed-width UTC form, so the text columns sort as times do.
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _entry(row: sqlite3.Row) -> OutboxEntry:
    return OutboxEntry(
        item=OutboxItem.model_validate_json(row["item"]),
        state=OutboxState(row["state"]),
        attempts=row["attempts"],
        next_attempt_at=datetime.fromisoformat(row["next_attempt_at"]),
        last_error=row["last_error"],
        result=json.loads(row["result"]) if row["result"] is not None else None,
        settled_at=datetime.fromisoformat(row["settled_at"]) if row["settled_at"] else None,
    )


class SqliteOutbox:
    """A :class:`~governor_core.engine.outbox.MemoryOutbox` in one SQLite file.

    The file's directory must exist and be writable (the compose stack's
    ``outbox`` volume, the engine's alone). The schema is created on first use.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._run(self._create)

    @property
    def path(self) -> Path:
        return self._path

    # ----- the port -------------------------------------------------------------

    async def add(self, items: Sequence[OutboxItem]) -> None:
        rows = [
            (
                item.idempotency_key,
                item.model_dump_json(),
                OutboxState.PENDING.value,
                _ts(item.created_at),
                _ts(item.created_at),
            )
            for item in items
        ]

        def write(db: sqlite3.Connection) -> None:
            db.executemany(
                "INSERT OR IGNORE INTO outbox (key, item, state, created_at, next_attempt_at) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )

        await self._call(write)

    async def due(self, now: datetime, limit: int) -> tuple[OutboxEntry, ...]:
        def read(db: sqlite3.Connection) -> list[sqlite3.Row]:
            return db.execute(
                f"SELECT {_COLUMNS} FROM outbox WHERE state = ? AND next_attempt_at <= ? "
                "ORDER BY created_at, key LIMIT ?",
                (OutboxState.PENDING.value, _ts(now), limit),
            ).fetchall()

        return tuple(_entry(row) for row in await self._call(read))

    async def next_due(self) -> datetime | None:
        def read(db: sqlite3.Connection) -> str | None:
            row = db.execute(
                "SELECT MIN(next_attempt_at) FROM outbox WHERE state = ?",
                (OutboxState.PENDING.value,),
            ).fetchone()
            value = row[0] if row is not None else None
            return value if isinstance(value, str) else None

        found = await self._call(read)
        return datetime.fromisoformat(found) if found is not None else None

    async def delivered(self, key: str, result: JsonObject, at: datetime) -> None:
        await self._settle(key, OutboxState.DELIVERED, at, result=json.dumps(result))

    async def retry(self, key: str, error: str, next_attempt_at: datetime) -> None:
        def write(db: sqlite3.Connection) -> None:
            db.execute(
                "UPDATE outbox SET attempts = attempts + 1, last_error = ?, next_attempt_at = ? "
                "WHERE key = ? AND state = ?",
                (error, _ts(next_attempt_at), key, OutboxState.PENDING.value),
            )

        await self._call(write)

    async def rejected(self, key: str, error: str, at: datetime) -> None:
        await self._settle(key, OutboxState.REJECTED, at, error=error)

    async def entry(self, key: str) -> OutboxEntry | None:
        def read(db: sqlite3.Connection) -> sqlite3.Row | None:
            row: sqlite3.Row | None = db.execute(
                f"SELECT {_COLUMNS} FROM outbox WHERE key = ?",
                (key,),
            ).fetchone()
            return row

        row = await self._call(read)
        return _entry(row) if row is not None else None

    # ----- storage ---------------------------------------------------------------

    async def _settle(
        self,
        key: str,
        state: OutboxState,
        at: datetime,
        *,
        result: str | None = None,
        error: str | None = None,
    ) -> None:
        def write(db: sqlite3.Connection) -> None:
            db.execute(
                "UPDATE outbox SET state = ?, attempts = attempts + 1, settled_at = ?, "
                "result = COALESCE(?, result), last_error = COALESCE(?, last_error) "
                "WHERE key = ? AND state = ?",
                (state.value, _ts(at), result, error, key, OutboxState.PENDING.value),
            )

        await self._call(write)

    @staticmethod
    def _create(db: sqlite3.Connection) -> None:
        db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self._path, timeout=30.0)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            with db:  # one transaction, committed on success
                yield db

    # Any: each call returns its own row shapes, checked at its call site.
    def _run(self, work: Callable[[sqlite3.Connection], Any]) -> Any:
        try:
            with self._connect() as db:
                return work(db)
        except (sqlite3.Error, OSError) as exc:
            raise OutboxError(f"the outbox at {self._path} failed: {exc}") from exc

    async def _call[T](self, work: Callable[[sqlite3.Connection], T]) -> T:
        result: T = await asyncio.to_thread(self._run, work)
        return result
