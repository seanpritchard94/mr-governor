"""Fakes for ``RunStore`` and ``CallLog``.

The run store builds on the core's in-memory stub. Both add what tests
need: a view of everything stored, failure injection, and (for the call log) the spend the
budget check would read. The fake gateway appends to a :class:`FakeCallLog`
for every call it serves, as agentgateway's access log does, so a test can
check the audit and budget paths against what the gateway really saw.
"""

from __future__ import annotations

from collections.abc import Iterable

from governor_core.budget import Spend
from governor_core.ports.call_log import CallKind, CallRecord, CallStatus, spend_of
from governor_core.ports.run_store import InMemoryRunStore, RunStoreError, StoredRef, StoreTree

__all__ = ["FakeCallLog", "FakeRunStore", "ReadOnlyRunStore"]


class FakeRunStore(InMemoryRunStore):
    """An in-memory run store that records each write and can be made to fail.

    Set :attr:`fail_writes` to an exception (a :class:`RunStoreError`, as an
    adapter would raise) to make every later write and delete raise it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.writes: list[StoredRef] = []
        self.deletes: list[StoredRef] = []
        self.fail_writes: RunStoreError | None = None

    async def write(self, ref: StoredRef, data: bytes) -> None:
        if self.fail_writes is not None:
            raise self.fail_writes
        await super().write(ref, data)
        self.writes.append(ref)

    async def delete(self, ref: StoredRef) -> None:
        if self.fail_writes is not None:
            raise self.fail_writes
        await super().delete(ref)
        self.deletes.append(ref)

    async def entries(self, run_id: str, tree: StoreTree) -> dict[str, bytes]:
        """Every entry of one run's tree, by name."""
        return {ref.name: await self.read(ref) for ref in await self.list(run_id, tree)}

    def reader(self) -> ReadOnlyRunStore:
        """A view that can only read, for a component that must not write."""
        return ReadOnlyRunStore(self)


class ReadOnlyRunStore:
    """Satisfies ``RunStoreReader`` and nothing more."""

    def __init__(self, store: InMemoryRunStore) -> None:
        self._store = store

    async def read(self, ref: StoredRef) -> bytes:
        return await self._store.read(ref)

    async def list(self, run_id: str, tree: StoreTree, prefix: str = "") -> tuple[StoredRef, ...]:
        return await self._store.list(run_id, tree, prefix)

    async def runs(self, tree: StoreTree) -> tuple[str, ...]:
        return await self._store.runs(tree)


class FakeCallLog:
    """The gateway's call record, in memory. The fake gateway appends to it."""

    def __init__(self, records: Iterable[CallRecord] = ()) -> None:
        self._all: list[CallRecord] = list(records)

    def append(self, record: CallRecord) -> None:
        self._all.append(record)

    async def records(self, sub: str) -> tuple[CallRecord, ...]:
        return tuple(r for r in self._all if r.sub == sub)

    @property
    def all(self) -> tuple[CallRecord, ...]:
        """Every record, oldest first."""
        return tuple(self._all)

    async def spend(self, sub: str) -> Spend:
        """What ``sub``'s calls count against its budget (:func:`spend_of`)."""
        return spend_of(await self.records(sub))

    def tool_calls(
        self, sub: str | None = None, *, status: CallStatus | None = None
    ) -> list[CallRecord]:
        """Tool call records, optionally for one subject and one status."""
        return [
            r
            for r in self._all
            if r.kind is CallKind.TOOL
            and (sub is None or r.sub == sub)
            and (status is None or r.status is status)
        ]
