"""mr-governor's Mem0 ``MemoryStore`` (plan 4.5): the adapter memory-service loads,
and, in :mod:`governor_memory_mem0.server`, the Mem0 server the infra/mem0 image runs."""

from importlib.metadata import version

from governor_memory_mem0.store import Mem0MemoryStore, mem0_user_id

__version__ = version("governor-memory-mem0")

__all__ = ["Mem0MemoryStore", "__version__", "mem0_user_id"]
