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
``results/`` and ``checkpoints/``), is refused on the way, and an entry
that is itself a link is never opened (deleting one removes only the link),
so no read, write or delete can leave its run. A read opens only regular
files, without blocking (a planted FIFO is not an entry).

Every OS error becomes a :class:`RunStoreError` (or
:class:`EntryNotFoundError`), and every descriptor is closed on every path.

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
from collections.abc import Callable, Generator
from contextlib import ExitStack
from pathlib import Path

from pydantic import TypeAdapter

from governor_core.ports.run_store import EntryNotFoundError, RunStoreError, StoredRef, StoreTree
from governor_core.types.ids import RunId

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
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_RUN_ID: TypeAdapter[str] = TypeAdapter(RunId)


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

    def _chain(
        self, stack: ExitStack, tree: StoreTree, run_id: str, dirs: list[str], *, create: bool
    ) -> list[int]:
        """Open the directories from the root to ``<tree>/<run>/<dirs...>``, never through a link.

        Returns the descriptors of the run's directory and of each of
        ``dirs``, in order; ``stack`` closes every descriptor opened.
        Raises ``_Missing`` when one is absent (or is a file).
        """
        _RUN_ID.validate_python(run_id)
        try:
            fd = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        except OSError as exc:
            raise RunStoreError(f"could not open the store root: {exc}") from exc
        stack.callback(os.close, fd)
        steps = [
            (TREE_DIRS[tree], f"the {tree.value} tree", "the store"),
            (run_id, f"{tree.value}/{run_id}", "its tree"),
            *((d, f"{tree.value}/{run_id}/{d}", "its run's directory") for d in dirs),
        ]
        chain: list[int] = []
        for name, what, outside in steps:
            fd = _open_dir(fd, name, create=create, what=what, outside=outside)
            stack.callback(os.close, fd)
            chain.append(fd)
        return chain[1:]

    def _parent(self, stack: ExitStack, ref: StoredRef, *, create: bool) -> tuple[list[int], str]:
        """The descriptor chain from the run's directory to the entry's, and the leaf name."""
        *dirs, leaf = ref.name.split("/")
        if leaf.startswith(TEMP_PREFIX):
            raise RunStoreError(f"entry name {ref.name!r} uses the reserved prefix {TEMP_PREFIX}")
        return self._chain(stack, ref.tree, ref.run_id, dirs, create=create), leaf

    # ----- RunStoreReader -------------------------------------------------------

    async def read(self, ref: StoredRef) -> bytes:
        return await asyncio.to_thread(_guarded, f"read {ref}", self._read, ref)

    def _read(self, ref: StoredRef) -> bytes:
        with ExitStack() as stack:
            try:
                chain, leaf = self._parent(stack, ref, create=False)
            except _Missing:
                raise EntryNotFoundError(ref) from None
            try:
                fd = os.open(leaf, _FILE_FLAGS, dir_fd=chain[-1])
            except FileNotFoundError, NotADirectoryError:
                raise EntryNotFoundError(ref) from None
            except OSError:
                if _is_link(chain[-1], leaf):
                    raise RunStoreError(
                        f"entry {ref} is a link, which could lead outside its run's directory"
                    ) from None
                raise
            stack.callback(os.close, fd)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise EntryNotFoundError(ref)  # a directory, a FIFO: not an entry
            # One buffer sized from the file (a checkpoint can be hundreds of MB).
            with os.fdopen(fd, "rb", closefd=False) as handle:
                return handle.read()

    async def list(self, run_id: str, tree: StoreTree, prefix: str = "") -> tuple[StoredRef, ...]:
        return await asyncio.to_thread(
            _guarded, f"list {tree.value}/{run_id}", self._list, run_id, tree, prefix
        )

    def _list(self, run_id: str, tree: StoreTree, prefix: str) -> tuple[StoredRef, ...]:
        with ExitStack() as stack:
            return tuple(
                sorted(self._entries(stack, run_id, tree, prefix), key=lambda ref: ref.name)
            )

    def _entries(
        self, stack: ExitStack, run_id: str, tree: StoreTree, prefix: str
    ) -> Generator[StoredRef]:
        """The run's entries, walked through descriptors so no link is followed."""
        try:
            (run_fd,) = self._chain(stack, tree, run_id, [], create=False)
        except _Missing:
            return
        walk = os.fwalk(".", dir_fd=run_fd, follow_symlinks=False, onerror=_unless_gone)
        for directory, _dirs, files, dir_fd in walk:
            relative = Path(directory)
            for filename in files:
                if filename.startswith(TEMP_PREFIX):
                    continue
                try:
                    mode = os.stat(filename, dir_fd=dir_fd, follow_symlinks=False).st_mode
                except FileNotFoundError:
                    continue  # deleted while the walk ran
                if not stat.S_ISREG(mode):
                    continue  # a link or anything else not written through the port
                name = (relative / filename).as_posix()
                if not name.startswith(prefix):
                    continue
                try:
                    yield StoredRef(run_id=run_id, tree=tree, name=name)
                except ValueError:
                    continue  # a file the port could not name was not written through it

    async def runs(self, tree: StoreTree) -> tuple[str, ...]:
        return await asyncio.to_thread(_guarded, f"list the runs of {tree.value}", self._runs, tree)

    def _runs(self, tree: StoreTree) -> tuple[str, ...]:
        base = self._root / TREE_DIRS[tree]
        try:
            children = sorted(p.name for p in base.iterdir() if p.is_dir() and not p.is_symlink())
        except FileNotFoundError:
            return ()
        found: list[str] = []
        for child in children:
            with ExitStack() as stack:
                try:
                    if next(self._entries(stack, child, tree, ""), None) is not None:
                        found.append(child)
                except ValueError:
                    continue  # not a run id
                except RunStoreError, OSError:
                    # A run that cannot be read is still listed, so whoever reads its
                    # records finds out (fail closed), never mistakes it for absent.
                    found.append(child)
        return tuple(found)

    # ----- RunStore -------------------------------------------------------------

    async def write(self, ref: StoredRef, data: bytes) -> None:
        await asyncio.to_thread(_guarded, f"write {ref}", self._write, ref, bytes(data))

    def _write(self, ref: StoredRef, data: bytes) -> None:
        with ExitStack() as stack:
            try:
                chain, leaf = self._parent(stack, ref, create=True)
            except _Missing as exc:
                raise RunStoreError(f"could not write {ref}: a parent is an entry") from exc
            parent = chain[-1]
            temp = f"{TEMP_PREFIX}{secrets.token_hex(8)}"
            try:
                fd = os.open(
                    temp,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o644,
                    dir_fd=parent,
                )
                try:
                    view = memoryview(data)
                    while view:
                        view = view[os.write(fd, view) :]
                    os.fsync(fd)
                finally:
                    os.close(fd)
                # A rename replaces a link at the entry's name, never what it points to.
                os.replace(temp, leaf, src_dir_fd=parent, dst_dir_fd=parent)
            except OSError as exc:
                with contextlib.suppress(OSError):
                    os.unlink(temp, dir_fd=parent)
                raise RunStoreError(f"could not write {ref}: {exc}") from exc
            _fsync(parent)

    async def delete(self, ref: StoredRef) -> None:
        await asyncio.to_thread(_guarded, f"delete {ref}", self._delete, ref)

    def _delete(self, ref: StoredRef) -> None:
        with ExitStack() as stack:
            try:
                chain, leaf = self._parent(stack, ref, create=False)
            except _Missing:
                return
            try:
                # Through the directory's descriptor: a link at the name goes, not its target.
                os.unlink(leaf, dir_fd=chain[-1])
            except FileNotFoundError, NotADirectoryError:
                return
            except OSError as exc:
                if _is_dir(chain[-1], leaf):
                    return  # a prefix of other entries, not an entry
                raise RunStoreError(f"could not delete {ref}: {exc}") from exc
            _fsync(chain[-1])
            _remove_empty_dirs(chain, ref.name.split("/")[:-1])


def _guarded[**P, T](action: str, call: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Run ``call``, turning any OS error it lets out into a :class:`RunStoreError`."""
    try:
        return call(*args, **kwargs)
    except OSError as exc:
        raise RunStoreError(f"could not {action}: {exc}") from exc


def _unless_gone(exc: OSError) -> None:
    """``fwalk``'s error handler: a directory that cannot be read fails the walk, never shrinks it."""
    if not isinstance(exc, FileNotFoundError):  # one removed while the walk ran is just gone
        raise exc


def _open_dir(parent: int, name: str, *, create: bool, what: str, outside: str) -> int:
    """Open ``name`` below the ``parent`` descriptor as a directory, never through a link."""
    if create:
        try:
            os.mkdir(name, dir_fd=parent)
        except FileExistsError:
            pass
        except OSError as exc:
            raise RunStoreError(f"could not create {what}: {exc}") from exc
        else:
            _fsync(parent)  # the new directory's own entry must survive a crash too
    try:
        return os.open(name, _DIR_FLAGS, dir_fd=parent)
    except FileNotFoundError:
        raise _Missing(what) from None
    except OSError as exc:
        try:
            mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
        except OSError:
            raise RunStoreError(f"could not open {what}: {exc}") from exc
        if stat.S_ISLNK(mode):
            raise RunStoreError(f"{what} resolves outside {outside}") from None
        if not stat.S_ISDIR(mode):
            raise _Missing(what) from None
        raise RunStoreError(f"could not open {what}: {exc}") from exc


def _is_link(parent: int, leaf: str) -> bool:
    try:
        return stat.S_ISLNK(os.stat(leaf, dir_fd=parent, follow_symlinks=False).st_mode)
    except OSError:
        return False


def _is_dir(parent: int, leaf: str) -> bool:
    try:
        return stat.S_ISDIR(os.stat(leaf, dir_fd=parent, follow_symlinks=False).st_mode)
    except OSError:
        return False


def _remove_empty_dirs(chain: list[int], dirs: list[str]) -> None:
    """Remove directories a delete left empty, deepest first, below the run's own directory.

    ``chain`` holds the descriptors of the run's directory and of each of
    ``dirs``; each removal goes through the descriptor of the directory
    above. The run's directory stays: a running tool server's container
    mounts it, and removing it would cut that mount off.
    """
    for depth in range(len(dirs) - 1, -1, -1):
        try:
            os.rmdir(dirs[depth], dir_fd=chain[depth])
        except OSError:
            return  # not empty, or busy: an empty directory left behind is harmless


def _fsync(fd: int) -> None:
    """Flush a directory's entry changes (a rename, an unlink, a new subdirectory) to disk,
    where the OS allows it."""
    with contextlib.suppress(OSError):
        os.fsync(fd)
