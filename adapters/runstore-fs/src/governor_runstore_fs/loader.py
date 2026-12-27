"""The ``governor.run_store`` entry point: ``fs = "governor_runstore_fs.loader:load"``."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from governor_core.ports.run_store import RunStore
from governor_core.registry import AdapterOptions, parse_options
from governor_runstore_fs.store import FsRunStore

__all__ = ["FsRunStoreOptions", "load"]


class FsRunStoreOptions(BaseModel):
    """``root``: the directory that holds ``runs/``, ``results/`` and ``checkpoints/``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    root: str = Field(min_length=1)


def load(options: AdapterOptions) -> RunStore:
    """Build an :class:`FsRunStore`. The root must exist and be a directory.

    The run store fails closed (it holds the audit record), so a missing root
    stops the service at start rather than at its first write.
    """
    parsed = parse_options(FsRunStoreOptions, options)
    root = Path(parsed.root)
    if not root.is_dir():
        raise NotADirectoryError(f"run store root {root} is not a directory")
    return FsRunStore(root)
