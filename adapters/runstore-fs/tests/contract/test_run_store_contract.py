"""The ``RunStore`` contract, against a store on a temporary directory."""

from pathlib import Path

import pytest

from governor_core.ports.run_store import RunStore
from governor_runstore_fs import FsRunStore
from governor_testkit.contracts.run_store import RunStoreContract


class TestFsRunStore(RunStoreContract):
    @pytest.fixture
    def run_store(self, tmp_path: Path) -> RunStore:
        return FsRunStore(tmp_path)
