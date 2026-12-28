"""The ``governor.memory`` entry point: ``fs = "governor_memory_fs.loader:load"``."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from governor_core.ports.memory import MemoryStore
from governor_core.registry import AdapterOptions, parse_options
from governor_memory_fs.store import FsMemoryStore

__all__ = ["FsMemoryStoreOptions", "load"]


class FsMemoryStoreOptions(BaseModel):
    """``root``: the directory that holds the store's ``items.jsonl``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    root: str = Field(min_length=1)


def load(options: AdapterOptions) -> MemoryStore:
    """Build an :class:`FsMemoryStore`. The root must exist and be a directory.

    Memory fails open (principle 5): if this raises, the registry falls back
    to the null store, which recalls nothing and refuses writes, so
    memory-service answers every write with an error and the engine's outbox
    keeps the items.
    """
    parsed = parse_options(FsMemoryStoreOptions, options)
    root = Path(parsed.root)
    if not root.is_dir():
        raise NotADirectoryError(f"memory store root {root} is not a directory")
    return FsMemoryStore(root)
