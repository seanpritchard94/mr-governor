"""The ``RunStore`` client for tool servers (architecture 7.1, "Files").

A tool server writes files by name, never by path, and only into its own
run's artifact and checkpoint trees. It may read those trees of earlier runs
(cross-run stacking, resume), and it can never reach the run records, which
only the engine writes. Names are checked by the core's
:class:`~governor_core.ports.run_store.StoredRef`, so an agent-chosen output
name such as ``generate_submission``'s cannot leave the run's tree.
"""

from __future__ import annotations

from governor_core.ports.run_store import RunStore, StoredRef, StoreTree
from governor_core.types.ids import RunId

__all__ = ["RunFiles", "RunFilesError", "TOOL_TREES"]

TOOL_TREES = frozenset({StoreTree.ARTIFACTS, StoreTree.CHECKPOINTS})
"""The trees a tool server may use. Run records are the engine's alone."""


class RunFilesError(PermissionError):
    """A tool server asked for a tree it may not use, or to write another run's files."""


class RunFiles:
    """One run's files, as its tool server sees them."""

    def __init__(self, store: RunStore, run_id: RunId) -> None:
        self._store = store
        self._ref = StoredRef(run_id=run_id, tree=StoreTree.ARTIFACTS, name="x")
        self.run_id: RunId = self._ref.run_id

    @staticmethod
    def _check_tree(tree: StoreTree) -> None:
        if tree not in TOOL_TREES:
            raise RunFilesError(f"a tool server may not use the {tree.value} tree")

    def ref(self, tree: StoreTree, name: str, *, run_id: RunId | None = None) -> StoredRef:
        """The entry ``name`` in ``tree``. Raises ``ValueError`` for a name that is not plain."""
        self._check_tree(tree)
        return StoredRef(run_id=run_id or self.run_id, tree=tree, name=name)

    async def write(self, tree: StoreTree, name: str, data: bytes) -> StoredRef:
        """Write ``name`` in this run's ``tree``, replacing any earlier entry."""
        ref = self.ref(tree, name)
        await self._store.write(ref, data)
        return ref

    async def read(self, tree: StoreTree, name: str, *, run_id: RunId | None = None) -> bytes:
        """Read ``name`` from ``tree``: this run's, or an earlier run's with ``run_id``."""
        return await self._store.read(self.ref(tree, name, run_id=run_id))

    async def list(
        self, tree: StoreTree, prefix: str = "", *, run_id: RunId | None = None
    ) -> tuple[StoredRef, ...]:
        self._check_tree(tree)
        return await self._store.list(run_id or self.run_id, tree, prefix)
