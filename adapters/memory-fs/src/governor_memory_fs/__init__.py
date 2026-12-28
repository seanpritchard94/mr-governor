"""The reference ``MemoryStore``: learned items as JSON lines on a volume (plan 4.1)."""

from importlib.metadata import version

from governor_memory_fs.store import FsMemoryStore, StoreCorruptError

__version__ = version("governor-memory-fs")

__all__ = ["FsMemoryStore", "StoreCorruptError", "__version__"]
