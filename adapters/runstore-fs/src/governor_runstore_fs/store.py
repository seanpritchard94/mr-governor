"""``FsRunStore``: the ``RunStore`` port on a directory, usually a shared volume (plan 1.9).

The root holds three trees, each split by run::

    <root>/runs/<run>/...         StoreTree.RECORDS      (only the engine writes)
    <root>/results/<run>/...      StoreTree.ARTIFACTS
    <root>/checkpoints/<run>/...  StoreTree.CHECKPOINTS

An entry's name is its path below ``<tree>/<run>/``. Names are checked by the
core's :class:`~governor_core.ports.run_store.StoredRef`, and the adapter
also refuses a path that resolves outside its run's directory (a symbolic
link planted in a tree), so no entry can leave its run.

Writes are atomic: the bytes go to a temporary file in the same directory,
which is flushed to disk and renamed over the entry, then the directory is
flushed. A crash mid-write leaves the earlier entry whole (review queue,
open finding 14). Temporary files are hidden from :meth:`FsRunStore.list`.

Which runs a process may write is enforced by its mounts, not here: a tool
server's container mounts only its own run's ``results/`` and
``checkpoints/`` read-write, earlier runs' read-only, and never ``runs/``
(the ``launcher-docker`` adapter sets those mounts up).
"""

from __future__ import annotations

import asyncio
import os
import secrets
from pathlib import Path

from governor_core.ports.run_store import EntryNotFoundError, RunStoreError, StoredRef, StoreTree

__all__ = ["TEMP_PREFIX", "TREE_DIRS", "FsRunStore"]

TREE_DIRS: dict[StoreTree, str] = {
    StoreTree.RECORDS: "runs",
    StoreTree.ARTIFACTS: "results",
    StoreTree.CHECKPOINTS: "checkpoints",
}
"""The directory each tree lives in, below the root (plan 1.9)."""

TEMP_PREFIX = ".mrg-tmp-"
"""Temporary files of unfinished writes start with this. ``list`` skips them;
an entry name cannot start with it, since names are plain segments and this
prefix is refused for the last one."""


class FsRunStore:
    """Run records, artifacts and checkpoints as files under ``root``."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def tree_dir(self, tree: StoreTree) -> Path:
        return self._root / TREE_DIRS[tree]

    def run_dir(self, run_id: str, tree: StoreTree) -> Path:
        """The directory of one run's tree (it may not exist yet)."""
        # Validate the run id the same way an entry does.
        StoredRef(run_id=run_id, tree=tree, name="x")
        return self.tree_dir(tree) / run_id

    def _path(self, ref: StoredRef) -> Path:
        if ref.name.rsplit("/", 1)[-1].startswith(TEMP_PREFIX):
            raise RunStoreError(f"entry name {ref.name!r} uses the reserved prefix {TEMP_PREFIX}")
        base = self._checked_run_dir(ref.run_id, ref.tree)
        path = base / ref.name
        # A symbolic link anywhere below the run's directory could point outside it.
        resolved = path.resolve()
        if not resolved.is_relative_to(base.resolve()) or resolved == base.resolve():
            raise RunStoreError(f"entry {ref} resolves outside its run's directory")
        return path

    def _checked_run_dir(self, run_id: str, tree: StoreTree) -> Path:
        """The run's directory, refused if it is itself a link that leads elsewhere."""
        base = self.run_dir(run_id, tree)
        if base.resolve() != self.tree_dir(tree).resolve() / run_id:
            raise RunStoreError(f"{tree.value}/{run_id} resolves outside its tree")
        return base

    # ----- RunStoreReader -------------------------------------------------------

    async def read(self, ref: StoredRef) -> bytes:
        return await asyncio.to_thread(self._read, ref)

    def _read(self, ref: StoredRef) -> bytes:
        path = self._path(ref)
        try:
            return path.read_bytes()
        except FileNotFoundError, NotADirectoryError, IsADirectoryError:
            raise EntryNotFoundError(ref) from None
        except OSError as exc:
            raise RunStoreError(f"could not read {ref}: {exc}") from exc

    async def list(self, run_id: str, tree: StoreTree, prefix: str = "") -> tuple[StoredRef, ...]:
        return await asyncio.to_thread(self._list, run_id, tree, prefix)

    def _list(self, run_id: str, tree: StoreTree, prefix: str) -> tuple[StoredRef, ...]:
        base = self._checked_run_dir(run_id, tree)
        found: list[StoredRef] = []
        try:
            walk = list(os.walk(base, followlinks=False))
        except OSError as exc:
            raise RunStoreError(f"could not list {tree.value}/{run_id}: {exc}") from exc
        for directory, _dirs, files in walk:
            relative = Path(directory).relative_to(base)
            for filename in files:
                if filename.startswith(TEMP_PREFIX):
                    continue
                full = Path(directory) / filename
                if full.is_symlink():
                    continue
                name = (relative / filename).as_posix()
                if not name.startswith(prefix):
                    continue
                try:
                    found.append(StoredRef(run_id=run_id, tree=tree, name=name))
                except ValueError:
                    continue  # a file the port could not name was not written through it
        return tuple(sorted(found, key=lambda ref: ref.name))

    async def runs(self, tree: StoreTree) -> tuple[str, ...]:
        return await asyncio.to_thread(self._runs, tree)

    def _runs(self, tree: StoreTree) -> tuple[str, ...]:
        base = self.tree_dir(tree)
        try:
            children = sorted(p for p in base.iterdir() if p.is_dir() and not p.is_symlink())
        except FileNotFoundError:
            return ()
        except OSError as exc:
            raise RunStoreError(f"could not list the runs of {tree.value}: {exc}") from exc
        found: list[str] = []
        for child in children:
            try:
                if self._list(child.name, tree, ""):
                    found.append(child.name)
            except ValueError:
                continue  # not a run id
        return tuple(found)

    # ----- RunStore -------------------------------------------------------------

    async def write(self, ref: StoredRef, data: bytes) -> None:
        await asyncio.to_thread(self._write, ref, bytes(data))

    def _write(self, ref: StoredRef, data: bytes) -> None:
        path = self._path(ref)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except (FileExistsError, NotADirectoryError) as exc:
            raise RunStoreError(f"could not write {ref}: a parent is an entry ({exc})") from exc
        except OSError as exc:
            raise RunStoreError(f"could not write {ref}: {exc}") from exc
        temp = path.parent / f"{TEMP_PREFIX}{secrets.token_hex(8)}"
        try:
            with open(temp, "xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, path)
            _fsync_dir(path.parent)
        except OSError as exc:
            temp.unlink(missing_ok=True)
            raise RunStoreError(f"could not write {ref}: {exc}") from exc

    async def delete(self, ref: StoredRef) -> None:
        await asyncio.to_thread(self._delete, ref)

    def _delete(self, ref: StoredRef) -> None:
        path = self._path(ref)
        if path.is_dir():
            return  # a prefix of other entries, not an entry
        try:
            path.unlink()
        except FileNotFoundError, NotADirectoryError:
            return
        except OSError as exc:
            raise RunStoreError(f"could not delete {ref}: {exc}") from exc
        _fsync_dir(path.parent)
        self._remove_empty_parents(path.parent, self.tree_dir(ref.tree) / ref.run_id)

    @staticmethod
    def _remove_empty_parents(directory: Path, run_dir: Path) -> None:
        """Remove directories the delete left empty, below the run's own directory.

        The run's directory stays: a running tool server's container mounts
        it, and removing it would cut that mount off.
        """
        current = directory
        while current != run_dir and current.is_relative_to(run_dir):
            try:
                current.rmdir()
            except OSError:
                return  # not empty, or busy: an empty directory left behind is harmless
            current = current.parent


def _fsync_dir(directory: Path) -> None:
    """Flush a directory entry change (a rename or unlink) to disk, where the OS allows it."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass  # some filesystems refuse fsync on a directory
    finally:
        os.close(fd)
