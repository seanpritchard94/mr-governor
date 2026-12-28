"""``AccessLogCallLog`` against the ``CallLog`` contract, in memory and kept in a file."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from governor_core.ports.call_log import CallLog, CallRecord
from governor_gateway_agentgateway import AccessLogCallLog
from governor_testkit.contracts.call_log import CallLogContract, MakeCallLog


class TestAccessLogCallLog(CallLogContract):
    @pytest.fixture
    def make_call_log(self) -> MakeCallLog:
        def make(records: Sequence[CallRecord]) -> CallLog:
            log = AccessLogCallLog()
            for record in records:
                log.append(record)
            return log

        return make


class TestAccessLogCallLogReadBack(CallLogContract):
    """Records written to the file by one log are what a fresh log reads back."""

    @pytest.fixture
    def make_call_log(self, tmp_path: Path) -> MakeCallLog:
        def make(records: Sequence[CallRecord]) -> CallLog:
            path = tmp_path / f"calls-{len(list(tmp_path.iterdir()))}.jsonl"
            writer = AccessLogCallLog(path)
            for record in records:
                writer.append(record)
            writer.close()
            return AccessLogCallLog(path)

        return make
