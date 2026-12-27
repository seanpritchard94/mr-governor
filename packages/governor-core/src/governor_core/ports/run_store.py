"""The ``RunStore`` port: run records and artifacts (architecture 7.1, "Files").

The store keeps three trees, each split by run:

- ``records``: audit log, phase records, attempt history, summaries. Only
  the engine writes them.
- ``artifacts``: out-of-fold predictions, holdout ids, deliverables.
- ``checkpoints``: written by the tool server, committed by the engine.

Entries are named, never addressed by path: a name is a relative POSIX path
of plain segments, so no name can leave its run's tree. The port is split
into a reader and a writer (Interface Segregation), so a component that only
reads, such as a report builder, cannot write.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Protocol, runtime_checkable

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from governor_core.fail_mode import FailMode
from governor_core.registry import Port
from governor_core.types.ids import RunId

__all__ = [
    "ENTRY_NAME_PATTERN",
    "EntryName",
    "RUN_STORE_PORT",
    "EntryNotFoundError",
    "InMemoryRunStore",
    "RunStore",
    "RunStoreError",
    "RunStoreReader",
    "StoreTree",
    "StoredRef",
]

ENTRY_NAME_PATTERN = r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$"
"""Plain segments joined by ``/``, with no leading ``/``. ``.`` and ``..``
segments are refused separately."""


def _no_dot_segments(name: str) -> str:
    if any(segment in (".", "..") for segment in name.split("/")):
        raise ValueError(f"entry name {name!r} has a '.' or '..' segment")
    return name


type EntryName = Annotated[
    str, Field(pattern=ENTRY_NAME_PATTERN, max_length=512), AfterValidator(_no_dot_segments)
]
"""An entry's name: plain segments joined by ``/``, none of them ``.`` or ``..``."""


class StoreTree(StrEnum):
    RECORDS = "records"
    ARTIFACTS = "artifacts"
    CHECKPOINTS = "checkpoints"


class StoredRef(BaseModel):
    """Names one entry: a run, a tree and a name within it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    tree: StoreTree
    name: EntryName

    def __str__(self) -> str:
        return f"{self.tree.value}/{self.run_id}/{self.name}"


class RunStoreError(Exception):
    """The store could not complete a request."""


class EntryNotFoundError(RunStoreError, KeyError):
    def __init__(self, ref: StoredRef) -> None:
        self.ref = ref
        super().__init__(f"no entry {ref}")


@runtime_checkable
class RunStoreReader(Protocol):
    async def read(self, ref: StoredRef) -> bytes:
        """The entry's bytes. Raises :class:`EntryNotFoundError` if there is none."""
        ...

    async def list(self, run_id: str, tree: StoreTree, prefix: str = "") -> tuple[StoredRef, ...]:
        """The entries of one run's tree whose names start with ``prefix``, sorted by name."""
        ...

    async def runs(self, tree: StoreTree) -> tuple[str, ...]:
        """The ids of the runs with at least one entry in ``tree``, sorted.

        A run the store cannot read is still listed (its reads then raise
        :class:`RunStoreError`), never left out: the engine prunes nothing
        across runs while one run's index cannot be read, and only knows
        that if the run is listed.

        The engine uses it to find earlier runs' checkpoint indexes on resume.
        """
        ...


@runtime_checkable
class RunStore(RunStoreReader, Protocol):
    async def write(self, ref: StoredRef, data: bytes) -> None:
        """Store ``data`` under ``ref``, replacing any earlier entry.

        A reader sees either the earlier entry or the whole new one, never
        part of it, so a crash mid-write cannot destroy what was there.
        """
        ...

    async def delete(self, ref: StoredRef) -> None:
        """Remove the entry ``ref``. Deleting a missing entry is not an error.

        Only the engine deletes, to prune checkpoints it no longer needs
        (plan 1.9).
        """
        ...


class InMemoryRunStore:
    """Keeps entries in a dict. The stub adapter; the testkit's fake builds on it."""

    def __init__(self) -> None:
        self._entries: dict[StoredRef, bytes] = {}

    async def write(self, ref: StoredRef, data: bytes) -> None:
        self._entries[ref] = bytes(data)

    async def delete(self, ref: StoredRef) -> None:
        self._entries.pop(ref, None)

    async def read(self, ref: StoredRef) -> bytes:
        try:
            return self._entries[ref]
        except KeyError:
            raise EntryNotFoundError(ref) from None

    async def list(self, run_id: str, tree: StoreTree, prefix: str = "") -> tuple[StoredRef, ...]:
        found = (
            ref
            for ref in self._entries
            if ref.run_id == run_id and ref.tree is tree and ref.name.startswith(prefix)
        )
        return tuple(sorted(found, key=lambda ref: ref.name))

    async def runs(self, tree: StoreTree) -> tuple[str, ...]:
        return tuple(sorted({ref.run_id for ref in self._entries if ref.tree is tree}))


RUN_STORE_PORT = Port[RunStore](name="run_store", fail_mode=FailMode.CLOSED)
"""It holds the audit record, so it has no "off" mode."""
