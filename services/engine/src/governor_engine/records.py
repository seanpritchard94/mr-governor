"""The audit log as an event subscriber (from GOVERNOR's ``security/audit.py``).

GOVERNOR's specialist called its ``AuditLogger`` directly, 16 times. The
engine now publishes domain events, and :class:`AuditRecorder` subscribes
(Observer). The bus is synchronous, so the handler only queues each event;
:meth:`AuditRecorder.flush` writes the run's ``audit.jsonl`` into the
records tree, which only the engine writes (an outbox, architecture 8).

**Until Phase 2 the log is not proof.** Tool-call entries come from the
worker's events, so each is marked ``"verified": false``. From 2.4 the
gateway's access log (the ``CallLog``) is the record of tool calls, and
worker events are checked against it.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict

from governor_core.events import DomainEvent, EventBus, Origin, Subscription
from governor_core.fail_mode import FailMode
from governor_core.ports.run_store import RunStore, StoredRef, StoreTree

__all__ = ["AUDIT_ENTRY", "AuditRecorder"]

AUDIT_ENTRY = "audit.jsonl"


class AuditRecorder:
    """Queues every event per run and writes the run's audit log on flush."""

    def __init__(self, store: RunStore) -> None:
        self._store = store
        self._lines: dict[str, list[str]] = defaultdict(list)
        self._written: dict[str, int] = {}
        self._lock = asyncio.Lock()

    def attach(self, bus: EventBus) -> Subscription:
        # Fail closed: losing an audit entry is a defect, so a handler error
        # reaches the publisher (the engine), which fails the run.
        return bus.subscribe(DomainEvent, self.record, fail_mode=FailMode.CLOSED)

    def record(self, event: DomainEvent) -> None:
        entry = json.loads(event.model_dump_json())
        entry["verified"] = event.origin is Origin.ENGINE
        self._lines[event.run_id].append(json.dumps(entry, sort_keys=True))

    def pending(self, run_id: str) -> int:
        return len(self._lines[run_id]) - self._written.get(run_id, 0)

    async def flush(self, run_id: str) -> None:
        """Write everything queued for ``run_id``. The store replaces the entry whole."""
        async with self._lock:
            lines = list(self._lines[run_id])
            if self._written.get(run_id) == len(lines):
                return
            data = "".join(f"{line}\n" for line in lines).encode()
            await self._store.write(
                StoredRef(run_id=run_id, tree=StoreTree.RECORDS, name=AUDIT_ENTRY), data
            )
            self._written[run_id] = len(lines)
