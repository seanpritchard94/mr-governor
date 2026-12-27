"""``FsRunStore``: the ``RunStore`` port on a directory, usually a shared volume (plan 1.9).

The root holds three trees, each split by run::

    <root>/runs/<run>/...         StoreTree.RECORDS      (only the engine writes)
    <root>/results/<run>/...      StoreTree.ARTIFACTS
    <root>/checkpoints/<run>/...  StoreTree.CHECKPOINTS

An entry's name is its path below ``<tree>/<run>/``. Names are checked by the
core's :class:`~governor_core.ports.run_store.StoredRef`, and the adapter
never follows a symbolic link: it opens each directory on the way to an
entry relative to the one before, with ``O_NOFOLLOW``, and acts on the entry
through that directory's descriptor. A link planted in a tree, even one
swapped in while the engine works (a tool server can write its own run's
``results/`` and ``checkpoints/``), is refused, so no read, write or delete
can leave its run.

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
import contextlib
import os
import secrets
import stat
from collections.abc import Generator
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


_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC


class _Missing(Exception):
    """A directory on the way to an entry does not exist (or is a file)."""


class FsRunStore:
    """Run records, artifacts and checkpoints as files under ``root``."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    # ----- descriptors ----------------------------------------------------------

    def _open_run(self, run_id: str, tree: StoreTree, *, create: bool) -> int:
        """A descriptor of the run's directory; ``_Missing`` if it is absent."""
        StoredRef(run_id=run_id, tree=tree, name="x")  # validates the run id
        try:
            root = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        except OSError as exc:
            raise RunStoreError(f"could not open the store root: {exc}") from exc
        try:
            tree_fd = _open_dir(root, TREE_DIRS[tree], create=create, what=f"the {tree.value} tree")
        finally:
            os.close(root)
        try:
            return _open_dir(
                tree_fd, run_id, create=create, what=f"{tree.value}/{run_id}", outside="its tree"
            )
        finally:
            os.close(tree_fd)

    def _open_parent(self, ref: StoredRef, *, create: bool) -> tuple[int, int, str]:
        """Descriptors of the run's directory and of the entry's directory, and the leaf name.

        Every directory below the run's is opened without following links.
        """
        leaf = ref.name.rsplit("/", 1)[-1]
        if leaf.startswith(TEMP_PREFIX):
            raise RunStoreError(f"entry name {ref.name!r} uses the reserved prefix {TEMP_PREFIX}")
        run_fd = self._open_run(ref.run_id, ref.tree, create=create)
        fd = os.dup(run_fd)
        try:
            for segment in ref.name.split("/")[:-1]:
                child = _open_dir(
                    fd, segment, create=create, what=str(ref), outside="its run's directory"
                )
                os.close(fd)
                fd = child
        except BaseException:
            os.close(fd)
            os.close(run_fd)
            raise
        return run_fd, fd, leaf

    # ----- RunStoreReader -------------------------------------------------------

    async def read(self, ref: StoredRef) -> bytes:
        return await asyncio.to_thread(self._read, ref)

    def _read(self, ref: StoredRef) -> bytes:
        try:
            run_fd, parent, leaf = self._open_parent(ref, create=False)
        except _Missing:
            raise EntryNotFoundError(ref) from None
        try:
            _refuse_link(parent, leaf, ref)
            try:
                fd = os.open(leaf, _FILE_FLAGS, dir_fd=parent)
            except FileNotFoundError, NotADirectoryError:
                raise EntryNotFoundError(ref) from None
            with os.fdopen(fd, "rb") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise EntryNotFoundError(ref)
                return handle.read()
        except IsADirectoryError:
            raise EntryNotFoundError(ref) from None
        except OSError as exc:
            raise RunStoreError(f"could not read {ref}: {exc}") from exc
        finally:
            os.close(parent)
            os.close(run_fd)

    async def list(self, run_id: str, tree: StoreTree, prefix: str = "") -> tuple[StoredRef, ...]:
        return await asyncio.to_thread(self._list, run_id, tree, prefix)

    def _list(self, run_id: str, tree: StoreTree, prefix: str) -> tuple[StoredRef, ...]:
        return tuple(sorted(self._entries(run_id, tree, prefix), key=lambda ref: ref.name))

    def _entries(self, run_id: str, tree: StoreTree, prefix: str) -> Generator[StoredRef]:
        """The run's entries, walked through descriptors so no link is followed."""
        try:
            run_fd = self._open_run(run_id, tree, create=False)
        except _Missing:
            return
        try:
            for directory, _dirs, files, dir_fd in os.fwalk(
                ".", dir_fd=run_fd, follow_symlinks=False
            ):
                relative = Path(directory)
                for filename in files:
                    if filename.startswith(TEMP_PREFIX):
                        continue
                    try:
                        if not stat.S_ISREG(
                            os.stat(filename, dir_fd=dir_fd, follow_symlinks=False).st_mode
                        ):
                            continue  # a link or anything else not written through the port
                    except OSError:
                        continue
                    name = (relative / filename).as_posix()
                    if not name.startswith(prefix):
                        continue
                    try:
                        yield StoredRef(run_id=run_id, tree=tree, name=name)
                    except ValueError:
                        continue  # a file the port could not name was not written through it
        except OSError as exc:
            raise RunStoreError(f"could not list {tree.value}/{run_id}: {exc}") from exc
        finally:
            os.close(run_fd)

    async def runs(self, tree: StoreTree) -> tuple[str, ...]:
        return await asyncio.to_thread(self._runs, tree)

    def _runs(self, tree: StoreTree) -> tuple[str, ...]:
        base = self._root / TREE_DIRS[tree]
        try:
            children = sorted(p.name for p in base.iterdir() if p.is_dir() and not p.is_symlink())
        except FileNotFoundError:
            return ()
        except OSError as exc:
            raise RunStoreError(f"could not list the runs of {tree.value}: {exc}") from exc
        found: list[str] = []
        for child in children:
            entries = self._entries(child, tree, "")
            try:
                if next(entries, None) is not None:
                    found.append(child)
            except ValueError:
                continue  # not a run id
            finally:
                entries.close()
        return tuple(found)

    # ----- RunStore -------------------------------------------------------------

    async def write(self, ref: StoredRef, data: bytes) -> None:
        await asyncio.to_thread(self._write, ref, bytes(data))

    def _write(self, ref: StoredRef, data: bytes) -> None:
        try:
            run_fd, parent, leaf = self._open_parent(ref, create=True)
        except _Missing as exc:
            raise RunStoreError(f"could not write {ref}: a parent is an entry") from exc
        temp = f"{TEMP_PREFIX}{secrets.token_hex(8)}"
        try:
            _refuse_link(parent, leaf, ref)
            fd = os.open(
                temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_FLAGS, 0o644, dir_fd=parent
            )
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, leaf, src_dir_fd=parent, dst_dir_fd=parent)
            _fsync(parent)
        except OSError as exc:
            with contextlib.suppress(OSError):
                os.unlink(temp, dir_fd=parent)
            raise RunStoreError(f"could not write {ref}: {exc}") from exc
        finally:
            os.close(parent)
            os.close(run_fd)

    async def delete(self, ref: StoredRef) -> None:
        await asyncio.to_thread(self._delete, ref)

    def _delete(self, ref: StoredRef) -> None:
        try:
            run_fd, parent, leaf = self._open_parent(ref, create=False)
        except _Missing:
            return
        try:
            _refuse_link(parent, leaf, ref)
            try:
                os.unlink(leaf, dir_fd=parent)
            except FileNotFoundError, NotADirectoryError:
                return
            except OSError as exc:
                if _is_dir(parent, leaf):
                    return  # a prefix of other entries, not an entry
                raise RunStoreError(f"could not delete {ref}: {exc}") from exc
            _fsync(parent)
        finally:
            os.close(parent)
        try:
            _remove_empty_dirs(run_fd, ref.name.split("/")[:-1])
        finally:
            os.close(run_fd)


def _open_dir(parent: int, name: str, *, create: bool, what: str, outside: str = "") -> int:
    """Open ``name`` below the ``parent`` descriptor as a directory, never through a link."""
    for attempt in range(2):
        try:
            return os.open(name, _DIR_FLAGS, dir_fd=parent)
        except FileNotFoundError:
            if not create or attempt:
                raise _Missing(what) from None
            with contextlib.suppress(FileExistsError):
                os.mkdir(name, dir_fd=parent)
        except OSError as exc:
            try:
                mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
            except OSError:
                raise RunStoreError(f"could not open {what}: {exc}") from exc
            if stat.S_ISLNK(mode):
                raise RunStoreError(f"{what} resolves outside {outside or 'the store'}") from None
            if not stat.S_ISDIR(mode):
                raise _Missing(what) from None
            raise RunStoreError(f"could not open {what}: {exc}") from exc
    raise _Missing(what)


def _refuse_link(parent: int, leaf: str, ref: StoredRef) -> None:
    try:
        mode = os.stat(leaf, dir_fd=parent, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return
    if stat.S_ISLNK(mode):
        raise RunStoreError(f"entry {ref} is a link, which could lead outside its run's directory")


def _is_dir(parent: int, leaf: str) -> bool:
    try:
        return stat.S_ISDIR(os.stat(leaf, dir_fd=parent, follow_symlinks=False).st_mode)
    except OSError:
        return False


def _remove_empty_dirs(run_fd: int, segments: list[str]) -> None:
    """Remove directories a delete left empty, deepest first, below the run's own directory.

    The run's directory stays: a running tool server's container mounts it,
    and removing it would cut that mount off. Each removal goes through the
    descriptor of the directory above, so no link is followed.
    """
    for depth in range(len(segments), 0, -1):
        try:
            parent = os.dup(run_fd)
            for segment in segments[: depth - 1]:
                child = os.open(segment, _DIR_FLAGS, dir_fd=parent)
                os.close(parent)
                parent = child
        except OSError:
            return
        try:
            os.rmdir(segments[depth - 1], dir_fd=parent)
        except OSError:
            return  # not empty, or busy: an empty directory left behind is harmless
        finally:
            os.close(parent)


def _fsync(fd: int) -> None:
    """Flush a directory entry change (a rename or unlink) to disk, where the OS allows it."""
    with contextlib.suppress(OSError):
        os.fsync(fd)
