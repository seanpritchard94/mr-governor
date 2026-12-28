"""The ``MemoryStore`` contract, against the real Mem0 server app with Mem0 in process."""

import pytest

from governor_core.ports.memory import MemoryStore
from governor_memory_mem0 import Mem0MemoryStore
from governor_testkit.contracts.memory import MemoryStoreContract


class TestMem0MemoryStore(MemoryStoreContract):
    @pytest.fixture
    def memory_store(self, mem0_store: Mem0MemoryStore) -> MemoryStore:
        return mem0_store
