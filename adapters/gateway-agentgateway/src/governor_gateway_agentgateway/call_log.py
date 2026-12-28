"""The ``CallLog`` adapter: agentgateway's access log as the system of record (plan 2.4).

The gateway streams its access log to the engine (``POST /v1/logs``, plan
2.3), and the engine appends each call record (:func:`call_record`) here.
:class:`AccessLogCallLog` keeps them by token ``sub``, oldest first, for the
two readers the port has: the refresh check's per-``sub`` tally (plan 2.1)
and the audit's reconciliation of the worker's events (plan 2.4).

**Deduplicated.** The gateway's OTLP exporter retries an export that timed
out, and the engine may have recorded it already, so the same record can
arrive twice. A record is kept once per its identity: the token's ``sub``
and ``jti``, the tool or model, the status and the gateway's timestamp. The
gateway logs each request once with its own timestamp and a session makes
its calls one at a time, so two real calls cannot share all five.

**Durable** when given a file: each new record is appended to it as one JSON
line and flushed, and the file is read back at start, so a restarted engine
keeps the gateway's record. The file is the engine's alone (its own volume
in the compose stack). A last line cut short by a crash is dropped with a
warning; any other line that does not parse stops the engine at start,
because a call log that silently lost records would under-count spend.
"""

from __future__ import annotations

import bisect
import logging
from collections import defaultdict
from pathlib import Path
from typing import IO

from pydantic import ValidationError

from governor_core.ports.call_log import CallRecord

__all__ = ["AccessLogCallLog", "CallLogFileError", "record_identity"]

_log = logging.getLogger(__name__)

type _Identity = tuple[str, str, str, str, str, str]


class CallLogFileError(ValueError):
    """The call log's file holds a line that is not a call record."""


def record_identity(record: CallRecord) -> _Identity:
    """What makes two records the same gateway log entry (see the module notes)."""
    subject = str(record.tool) if record.tool is not None else (record.model or "")
    return (
        record.sub,
        record.jti,
        record.kind.value,
        subject,
        record.status.value,
        record.occurred_at.isoformat(),
    )


class AccessLogCallLog:
    """The gateway's call records by ``sub``, deduplicated, optionally kept in ``path``.

    Satisfies ``CallLog`` and ``CallLogWriter``.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._by_sub: dict[str, list[CallRecord]] = defaultdict(list)
        self._seen: set[_Identity] = set()
        self._file: IO[str] | None = None
        if path is not None:
            for record in _read(path):
                self._keep(record)
            self._file = path.open("a", encoding="utf-8")

    def append(self, record: CallRecord) -> None:
        """Keep ``record`` unless it is one already kept (a retried export)."""
        if not self._keep(record):
            return
        if self._file is not None:
            self._file.write(record.model_dump_json() + "\n")
            self._file.flush()

    async def records(self, sub: str) -> tuple[CallRecord, ...]:
        return tuple(self._by_sub.get(sub, ()))

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _keep(self, record: CallRecord) -> bool:
        identity = record_identity(record)
        if identity in self._seen:
            return False
        self._seen.add(identity)
        # Exports can arrive out of order: keep each subject's records by time.
        bisect.insort_right(self._by_sub[record.sub], record, key=lambda r: r.occurred_at)
        return True


def _read(path: Path) -> list[CallRecord]:
    if not path.exists():
        return []
    text = path.read_text("utf-8")
    lines = text.split("\n")
    torn = lines.pop() if lines else ""  # after the last newline: empty unless cut short
    records: list[CallRecord] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(CallRecord.model_validate_json(line))
        except ValidationError as exc:
            raise CallLogFileError(f"{path} line {number} is not a call record: {exc}") from exc
    if torn.strip():
        try:
            records.append(CallRecord.model_validate_json(torn))
        except ValidationError:
            _log.warning("Dropped a call record cut short at the end of %s", path)
            # Rewrite without the torn tail, so the next append starts a clean line.
            path.write_text(text[: len(text) - len(torn)], "utf-8")
        else:
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\n")
    return records
