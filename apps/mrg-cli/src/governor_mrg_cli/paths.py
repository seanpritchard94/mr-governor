"""Joining a name someone else chose (the engine, a compiler) under a directory we chose."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

__all__ = ["UnsafeNameError", "safe_join"]


class UnsafeNameError(ValueError):
    """The name would leave the directory, or names no file."""


def safe_join(root: Path, name: str) -> Path:
    """``root/name``, refusing an absolute name, an empty one, or one with ``.`` or ``..`` parts."""
    parts = PurePosixPath(name).parts
    if not parts or any(part in ("", ".", "..") for part in parts) or name.startswith("/"):
        raise UnsafeNameError(f"unsafe name {name!r}")
    return root.joinpath(*parts)
