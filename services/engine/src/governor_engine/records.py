"""The audit log as an event subscriber (from GOVERNOR's ``security/audit.py``).

GOVERNOR's specialist called its ``AuditLogger`` directly, 16 times. The
engine now publishes domain events, and :class:`AuditRecorder` subscribes
(Observer). The bus is synchronous, so the handler only queues each event;
:meth:`AuditRecorder.flush` writes the run's ``audit.jsonl`` into the
records tree, which only the engine writes (an outbox, architecture 8).

**The gateway's access log is the record of tool calls** (plan 2.4). On
flush the recorder reads the run's calls from the ``CallLog`` (the engine
token's, the catalog token's and each phase visit's ``sub``) and writes each
as a ``gateway_call`` entry, ``"verified": true``. Worker events stay
``"verified": false``: they are the worker's claims. The recorder then
reconciles each visit's ``ToolCalled`` events with the gateway's records of
the visit's token, tool by tool:

- a gateway record no worker event reports is ``omitted``;
- a worker event no gateway record backs is ``invented``, unless the
  gateway logged a tool-call limit refusal for the visit (which names no
  tool) to explain an error result;
- job-status polls are counted, not reconciled (the worker polls inside one
  call), and a call the worker refused itself (``reached_gateway`` false)
  is not looked for.

From plan 3.3 the LLM listener checks each model call's token too, so the
gateway's records include the run's model calls, with the cost the gateway
metered. They are written as ``gateway_call`` entries like tool calls, and
the summary gives their count and cost, in all and by role: the cost of
record for the run. The worker publishes no event per model call, so they
are not reconciled one by one.

Each mismatch is an ``audit_mismatch`` entry, and an ``audit_reconciliation``
entry sums the run up (with ``call_log_error`` set, and nothing
reconciled, when the call log could not be read: the events are written
anyway). The gateway exports its log in batches, so a call made
just before the run ended may not have arrived yet: while any worker event is
unbacked the recorder reads the log again, for up to ``settle``.

Engine events are trusted (``"verified": true``), and the engine's own calls
are recorded but not reconciled: the engine publishes no event per call.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal

from governor_core.engine import catalog_sub, engine_sub, phase_sub
from governor_core.events import (
    DomainEvent,
    EventBus,
    Origin,
    PhaseStarted,
    Subscription,
    ToolCalled,
)
from governor_core.fail_mode import FailMode
from governor_core.policy.names import QualifiedTool
from governor_core.ports.call_log import CallKind, CallLog, CallRecord, CallStatus
from governor_core.ports.run_store import RunStore, StoredRef, StoreTree
from governor_core.types.json import JsonObject
from governor_runtime.jobs import JOB_STATUS_TOOL

__all__ = ["AUDIT_ENTRY", "DEFAULT_SETTLE", "AuditRecorder", "Reconciliation", "reconcile"]

_log = logging.getLogger(__name__)

AUDIT_ENTRY = "audit.jsonl"
DEFAULT_SETTLE = timedelta(seconds=15)
"""How long a flush waits for the gateway's last export (agentgateway batches its log)."""
_POLL_SECONDS = 0.5

type Sleep = Callable[[float], Awaitable[None]]


@dataclass(slots=True)
class Reconciliation:
    """One run's worker events checked against the gateway's records."""

    matched: dict[int, bool] = field(default_factory=dict)
    """For each reconciled worker event (by its index in the run's events), whether a record backs it."""
    omitted: list[JsonObject] = field(default_factory=list)
    invented: list[JsonObject] = field(default_factory=list)
    gateway_calls: int = 0
    job_status_calls: int = 0
    limit_refusals: int = 0
    unrouted_calls: int = 0
    worker_calls: int = 0
    local_refusals: int = 0
    model_calls: int = 0
    """The gateway's model calls (plan 3.3): every one it logged, refused ones included."""
    model_cost_usd: Decimal = Decimal(0)
    """What the gateway metered for the run's model calls (the budget of record)."""
    model_cost_by_role: dict[str, Decimal] = field(default_factory=dict)

    def summary(self, run_id: str, *, settled: bool, error: str | None = None) -> JsonObject:
        return {
            "kind": "audit_reconciliation",
            "run_id": run_id,
            "call_log_error": error,
            "gateway_calls": self.gateway_calls,
            "job_status_calls": self.job_status_calls,
            "limit_refusals": self.limit_refusals,
            "unrouted_calls": self.unrouted_calls,
            "worker_calls": self.worker_calls,
            "local_refusals": self.local_refusals,
            "model_calls": self.model_calls,
            "model_cost_usd": str(self.model_cost_usd),
            "model_cost_by_role": {
                role: str(usd) for role, usd in sorted(self.model_cost_by_role.items())
            },
            "omitted": len(self.omitted),
            "invented": len(self.invented),
            "settled": settled,
            "verified": True,
        }


def _is_job_status(tool: str, job_status_tool: str) -> bool:
    try:
        return QualifiedTool.parse(tool).tool == job_status_tool
    except ValueError:
        return False


def reconcile(
    run_id: str,
    events: Sequence[DomainEvent],
    records: Mapping[str, Sequence[CallRecord]],
    *,
    job_status_tool: str = JOB_STATUS_TOOL,
) -> Reconciliation:
    """Check each visit's worker ``ToolCalled`` events against ``records`` (by ``sub``).

    Pure: the same events and records give the same answer.
    """
    out = Reconciliation()
    for sub_records in records.values():
        for record in sub_records:
            if record.kind is CallKind.MODEL:
                out.model_calls += 1
                out.model_cost_usd += record.cost.usd
                role = record.role or "unknown"
                out.model_cost_by_role[role] = (
                    out.model_cost_by_role.get(role, Decimal(0)) + record.cost.usd
                )
            elif record.status is CallStatus.LIMITED:
                out.limit_refusals += 1
            elif record.status is CallStatus.UNROUTED:
                out.unrouted_calls += 1
            elif record.job_status:
                out.job_status_calls += 1
            else:
                out.gateway_calls += 1
    by_visit: dict[int, list[tuple[int, ToolCalled]]] = defaultdict(list)
    visits: set[int] = set()
    for index, event in enumerate(events):
        if isinstance(event, PhaseStarted):
            visits.add(event.visit)
        elif isinstance(event, ToolCalled) and event.origin is Origin.WORKER:
            visits.add(event.visit)
            if not event.reached_gateway:
                out.local_refusals += 1
            elif not _is_job_status(event.tool, job_status_tool):
                out.worker_calls += 1
                by_visit[event.visit].append((index, event))
    for visit in sorted(visits):
        sub = phase_sub(run_id, visit)
        recorded = [r for r in records.get(sub, ()) if r.kind is CallKind.TOOL]
        unmatched: Counter[str] = Counter(
            str(r.tool) for r in recorded if r.tool is not None and not r.job_status
        )
        # Records that name no tool, which can only explain an error result.
        limits = sum(1 for r in recorded if r.status is CallStatus.LIMITED)
        unrouted = sum(1 for r in recorded if r.status is CallStatus.UNROUTED)
        for index, event in by_visit.get(visit, ()):
            if unmatched[event.tool] > 0:
                unmatched[event.tool] -= 1
                out.matched[index] = True
            elif event.is_error and limits > 0:
                limits -= 1  # the gateway refused it over the limit, logging no tool
                out.matched[index] = True
            elif event.is_error and unrouted > 0:
                unrouted -= 1  # the gateway could route it to no target, logging no tool
                out.matched[index] = True
            else:
                out.matched[index] = False
                out.invented.append(
                    _mismatch(run_id, sub, visit, "invented", event.tool, event.call_id)
                )
        for tool, count in sorted(unmatched.items()):
            for _ in range(count):
                out.omitted.append(_mismatch(run_id, sub, visit, "omitted", tool, None))
        for _ in range(limits + unrouted):
            out.omitted.append(_mismatch(run_id, sub, visit, "omitted", None, None))
    return out


def _mismatch(
    run_id: str, sub: str, visit: int, problem: str, tool: str | None, call_id: str | None
) -> JsonObject:
    return {
        "kind": "audit_mismatch",
        "run_id": run_id,
        "sub": sub,
        "visit": visit,
        "problem": problem,
        "tool": tool,
        "call_id": call_id,
        "verified": True,
    }


def _gateway_entry(run_id: str, record: CallRecord) -> JsonObject:
    entry: JsonObject = json.loads(record.model_dump_json())
    entry["call_kind"] = entry.pop("kind")
    entry.update(kind="gateway_call", run_id=run_id, source="gateway", verified=True)
    return entry


class AuditRecorder:
    """Queues every event per run, and on flush writes the run's audit log with the gateway's record."""

    def __init__(
        self,
        store: RunStore,
        call_log: CallLog,
        *,
        settle: timedelta = DEFAULT_SETTLE,
        sleep: Sleep = asyncio.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        job_status_tool: str = JOB_STATUS_TOOL,
    ) -> None:
        self._store = store
        self._call_log = call_log
        self._settle = settle.total_seconds()
        self._sleep = sleep
        self._monotonic = monotonic
        self._job_status_tool = job_status_tool
        self._events: dict[str, list[DomainEvent]] = defaultdict(list)
        self._written: dict[str, int] = {}
        self._lock = asyncio.Lock()

    def attach(self, bus: EventBus) -> Subscription:
        # Fail closed: losing an audit entry is a defect, so a handler error
        # reaches the publisher (the engine), which fails the run.
        return bus.subscribe(DomainEvent, self.record, fail_mode=FailMode.CLOSED)

    def record(self, event: DomainEvent) -> None:
        self._events[event.run_id].append(event)

    def pending(self, run_id: str) -> int:
        return len(self._events[run_id]) - self._written.get(run_id, 0)

    async def flush(self, run_id: str) -> None:
        """Write the run's audit log: its events, the gateway's calls and their reconciliation.

        The store replaces the entry whole.
        """
        async with self._lock:
            events = list(self._events[run_id])
            if self._written.get(run_id) == len(events):
                return
            error: str | None = None
            try:
                records, result, settled = await self._settled(run_id, events)
            except Exception as exc:
                # The events the engine holds are still written: a call log
                # that cannot be read must not cost the run its audit log.
                _log.exception("Could not read the call log for the audit of %s", run_id)
                error = f"{type(exc).__name__}: {exc}"
                records, result, settled = {}, Reconciliation(), False
            lines: list[JsonObject] = []
            for index, event in enumerate(events):
                entry: JsonObject = json.loads(event.model_dump_json())
                entry["verified"] = event.origin is Origin.ENGINE
                if index in result.matched:
                    entry["gateway_match"] = result.matched[index]
                lines.append(entry)
            gateway = sorted(
                (r for sub_records in records.values() for r in sub_records),
                key=lambda r: r.occurred_at,
            )
            lines.extend(_gateway_entry(run_id, r) for r in gateway)
            lines.extend(result.omitted)
            lines.extend(result.invented)
            lines.append(result.summary(run_id, settled=settled, error=error))
            data = "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines).encode()
            await self._store.write(
                StoredRef(run_id=run_id, tree=StoreTree.RECORDS, name=AUDIT_ENTRY), data
            )
            self._written[run_id] = len(events)

    async def _settled(
        self, run_id: str, events: Sequence[DomainEvent]
    ) -> tuple[dict[str, tuple[CallRecord, ...]], Reconciliation, bool]:
        """The run's records and their reconciliation, read again until no worker event is unbacked."""
        subs = _subjects(run_id, events)
        started = self._monotonic()
        while True:
            records = {sub: await self._call_log.records(sub) for sub in subs}
            result = reconcile(run_id, events, records, job_status_tool=self._job_status_tool)
            if not result.invented:
                return records, result, True
            if self._monotonic() - started >= self._settle:
                return records, result, False
            await self._sleep(_POLL_SECONDS)


def _subjects(run_id: str, events: Iterable[DomainEvent]) -> list[str]:
    visits = sorted({e.visit for e in events if isinstance(e, (PhaseStarted, ToolCalled))})
    return [engine_sub(run_id), catalog_sub(run_id), *(phase_sub(run_id, v) for v in visits)]
