"""The SQLite outbox runs the ``MemoryOutbox`` contract, reopened from its file too."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from governor_core.engine.outbox import MemoryOutbox, OutboxError
from governor_engine.outbox import SqliteOutbox
from governor_testkit.contracts._support import run
from governor_testkit.contracts.outbox import MemoryOutboxContract, outbox_item


class TestSqliteOutbox(MemoryOutboxContract):
    @pytest.fixture
    def outbox(self, tmp_path: Path) -> MemoryOutbox:
        return SqliteOutbox(tmp_path / "outbox.sqlite3")

    @pytest.fixture
    def reopen(self) -> Callable[[MemoryOutbox], MemoryOutbox] | None:
        def again(outbox: MemoryOutbox) -> MemoryOutbox:
            assert isinstance(outbox, SqliteOutbox)
            return SqliteOutbox(outbox.path)

        return again


def test_a_directory_that_does_not_exist_is_an_outbox_error(tmp_path: Path) -> None:
    with pytest.raises(OutboxError):
        SqliteOutbox(tmp_path / "missing" / "outbox.sqlite3")


def test_a_damaged_file_is_an_outbox_error_on_use(tmp_path: Path) -> None:
    path = tmp_path / "outbox.sqlite3"
    outbox = SqliteOutbox(path)
    path.write_bytes(b"not a database" * 100)
    for suffix in ("-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    with pytest.raises(OutboxError):
        run(outbox.add([outbox_item(0)]))
