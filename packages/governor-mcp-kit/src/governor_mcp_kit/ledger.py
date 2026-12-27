"""The state ledger and the closing handle every tool call writes through.

Ported from GOVERNOR's ``governor_server/state/`` (``base.py``, ``memory.py``,
``ledger.py``): a single-value object store per key (``put(key, None)`` is
the idiom for clearing a key), a thread-safe in-memory backend, and a
human-readable summary.

Two changes from GOVERNOR:

- **The summary is generic.** GOVERNOR's summary special-cased
  ``_config_readme`` and a stale ``best_model``, which are data-science keys.
  Those renderers move to the DS pack (1.2); the kit renders every value by
  its type, plus :func:`tabular_renderer`, which shows a table's shape and
  its column growth since the key's first value (GOVERNOR's behaviour, found
  by duck typing, so the kit never imports a dataframe library). A server
  passes its own :data:`SummaryRenderer` list.
- **Tools write through a** :class:`LedgerHandle` **, never to the ledger.** A
  handle stages its writes and applies them all at once when the call
  completes (:meth:`LedgerHandle.commit`), so a multi-key write such as
  ``resample``'s is never cut in half (open review finding 9). When a job is
  cancelled or times out, the kit closes its handle: the staged writes are
  dropped, and any later write raises :class:`LedgerClosedError`, so a
  thread that keeps running cannot change the ledger (plan 1.1).
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "DEFAULT_RENDERERS",
    "LedgerClosedError",
    "LedgerHandle",
    "LedgerReadOnlyError",
    "MemoryBackend",
    "StateBackend",
    "StateLedger",
    "SummaryContext",
    "SummaryRenderer",
    "tabular_renderer",
]

# Any, throughout this module: ledger values are arbitrary Python objects
# (dataframes, fitted models, numbers), which the kit stores and never reads.


@runtime_checkable
class StateBackend(Protocol):
    """Pluggable persistence for the state ledger. Stores a single value per key."""

    async def put(self, key: str, value: Any, metadata: Mapping[str, Any] | None = None) -> None:
        """Store ``value`` under ``key``, replacing any prior value."""
        ...

    async def put_many(self, items: Mapping[str, Any]) -> None:
        """Store every item at once: a concurrent reader sees all of them or none."""
        ...

    async def get(self, key: str) -> Any:
        """The value for ``key``. Raises :class:`KeyError` if absent."""
        ...

    async def list_keys(self) -> list[str]:
        """Every key that has a stored value, in insertion order."""
        ...


class MemoryBackend:
    """Dict-of-values backend. A lock serialises access, so job threads can share it."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[Any, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    async def put(self, key: str, value: Any, metadata: Mapping[str, Any] | None = None) -> None:
        with self._lock:
            self._store[key] = (value, dict(metadata or {}))

    async def put_many(self, items: Mapping[str, Any]) -> None:
        with self._lock:
            for key, value in items.items():
                self._store[key] = (value, {})

    async def get(self, key: str) -> Any:
        with self._lock:
            if key not in self._store:
                raise KeyError(key)
            return self._store[key][0]

    async def list_keys(self) -> list[str]:
        with self._lock:
            return list(self._store)


@dataclass(frozen=True, slots=True)
class SummaryContext:
    """What a renderer may consult besides the value it renders."""

    values: Mapping[str, Any]
    """Every key's current value, so a renderer can read a related key."""
    original_ncols: Mapping[str, int]
    """The column count of each tabular key's first value."""


type SummaryRenderer = Callable[[str, Any, SummaryContext], str | None]
"""Renders one ledger entry's summary line, or returns ``None`` to leave it to the next."""


def _has_table_shape(value: Any) -> bool:
    shape = getattr(value, "shape", None)
    return hasattr(value, "columns") and isinstance(shape, tuple) and len(shape) == 2


def tabular_renderer(key: str, value: Any, context: SummaryContext) -> str | None:
    """A table's rows, its columns and their growth since the key's first value."""
    if not _has_table_shape(value):
        return None
    rows, n_cols = int(value.shape[0]), int(value.shape[1])
    original = context.original_ncols.get(key, n_cols)
    delta = n_cols - original
    if delta > 0:
        growth = f" × {n_cols} columns (↑ {delta} since original {original})"
    elif delta < 0:
        growth = f" × {n_cols} columns (↓ {-delta} since original {original})"
    else:
        growth = f" × {n_cols} columns"
    columns = list(value.columns)
    return f"  {key} ({type(value).__name__}): {rows} rows{growth}, columns: {columns}"


DEFAULT_RENDERERS: tuple[SummaryRenderer, ...] = (tabular_renderer,)


class StateLedger:
    """Key-value store over a :class:`StateBackend`, with a human-readable summary.

    It tracks the first column count of each tabular key, so the summary
    can show feature-count growth across visits (GOVERNOR's behaviour).
    """

    def __init__(
        self,
        backend: StateBackend | None = None,
        *,
        renderers: Sequence[SummaryRenderer] = DEFAULT_RENDERERS,
    ) -> None:
        self._backend: StateBackend = backend if backend is not None else MemoryBackend()
        self._renderers = tuple(renderers)
        self._original_ncols: dict[str, int] = {}
        self._ncols_lock = threading.Lock()

    def _track(self, key: str, value: Any) -> None:
        if _has_table_shape(value):
            with self._ncols_lock:
                self._original_ncols.setdefault(key, int(value.shape[1]))

    async def put(self, key: str, value: Any, metadata: Mapping[str, Any] | None = None) -> None:
        """Store ``value`` under ``key``, replacing any prior value.

        Tools never call this: they write through a :class:`LedgerHandle`.
        The server's own start-up (loading a dataset) does.
        """
        self._track(key, value)
        await self._backend.put(key, value, metadata)

    async def put_many(self, items: Mapping[str, Any]) -> None:
        """Store every item at once (a concurrent reader sees all or none)."""
        for key, value in items.items():
            self._track(key, value)
        await self._backend.put_many(items)

    async def get(self, key: str) -> Any:
        """The value for ``key``. Raises :class:`KeyError` if absent."""
        return await self._backend.get(key)

    async def list_keys(self) -> list[str]:
        return await self._backend.list_keys()

    async def summary(self) -> str:
        """Human-readable listing of the ledger's contents."""
        keys = await self._backend.list_keys()
        if not keys:
            return "State Ledger: (empty)"
        values: dict[str, Any] = {}
        for key in keys:
            try:
                values[key] = await self._backend.get(key)
            except KeyError:
                continue  # removed between the listing and the read
        with self._ncols_lock:
            context = SummaryContext(values=values, original_ncols=dict(self._original_ncols))
        lines = ["State Ledger:"]
        for key, value in values.items():
            line = next(
                (
                    rendered
                    for renderer in self._renderers
                    if (rendered := renderer(key, value, context)) is not None
                ),
                f"  {key} ({type(value).__name__})",
            )
            lines.append(line)
        return "\n".join(lines)


class LedgerClosedError(RuntimeError):
    """A write through a handle that was closed (the job was cancelled or timed out)."""


class LedgerReadOnlyError(RuntimeError):
    """A write through a read-only handle (an unfenced tool, which may not change the ledger)."""


class _HandleState(Enum):
    OPEN = auto()
    COMMITTING = auto()
    COMMITTED = auto()
    CLOSED = auto()


class LedgerHandle:
    """One tool call's view of the ledger: reads see its own staged writes.

    Writes are staged until :meth:`commit`, which applies them all at once.
    :meth:`close` discards them and refuses later writes. ``put`` and
    ``get`` may be called from a job's thread; ``commit`` and ``close`` run
    on the server's event loop. Once ``close`` has returned, either the
    commit happened completely before it, or it never will.
    """

    def __init__(self, ledger: StateLedger, *, label: str, read_only: bool = False) -> None:
        self._ledger = ledger
        self.label = label
        self.read_only = read_only
        self._staged: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._state = _HandleState.OPEN
        self._commit_done = asyncio.Event()

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._state is _HandleState.OPEN

    @property
    def committed(self) -> bool:
        """Whether the staged writes were applied (or are being applied)."""
        with self._lock:
            return self._state in (_HandleState.COMMITTING, _HandleState.COMMITTED)

    @property
    def staged_keys(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._staged)

    async def put(self, key: str, value: Any) -> None:
        """Stage ``value`` under ``key``. Raises :class:`LedgerClosedError` once closed."""
        if self.read_only:
            raise LedgerReadOnlyError(f"{self.label} is read-only, so it may not write {key!r}")
        with self._lock:
            if self._state is not _HandleState.OPEN:
                raise LedgerClosedError(
                    f"{self.label}: the ledger handle is closed, so the write to {key!r} was dropped"
                )
            self._staged[key] = value

    async def get(self, key: str) -> Any:
        """The staged value for ``key`` if there is one, else the ledger's."""
        with self._lock:
            if key in self._staged:
                return self._staged[key]
        return await self._ledger.get(key)

    async def list_keys(self) -> list[str]:
        keys = await self._ledger.list_keys()
        with self._lock:
            extra = [key for key in self._staged if key not in keys]
        return keys + extra

    async def summary(self) -> str:
        """The ledger's summary (staged writes are not shown until committed)."""
        return await self._ledger.summary()

    async def commit(self) -> bool:
        """Apply the staged writes at once. ``False`` if the handle was closed first."""
        with self._lock:
            if self._state is not _HandleState.OPEN:
                return False
            self._state = _HandleState.COMMITTING
            items = dict(self._staged)
            self._staged.clear()
        try:
            if items:
                await self._ledger.put_many(items)
        finally:
            with self._lock:
                self._state = _HandleState.COMMITTED
            self._commit_done.set()
        return True

    async def close(self) -> None:
        """Discard the staged writes and refuse later ones. Waits for a commit in progress."""
        with self._lock:
            committing = self._state is _HandleState.COMMITTING
            if self._state is _HandleState.OPEN:
                self._state = _HandleState.CLOSED
                self._staged.clear()
        if committing:
            await self._commit_done.wait()
