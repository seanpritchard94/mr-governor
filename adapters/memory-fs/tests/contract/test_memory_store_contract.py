"""The ``MemoryStore`` contract, against a store on a temporary directory."""

from pathlib import Path

import pytest

from governor_core.ports.memory import MemoryStore
from governor_memory_fs import FsMemoryStore
from governor_testkit.contracts.memory import MemoryExportContract, MemoryStoreContract


class TestFsMemoryStore(MemoryStoreContract, MemoryExportContract):
    @pytest.fixture
    def memory_store(self, tmp_path: Path) -> MemoryStore:
        return FsMemoryStore(tmp_path)
