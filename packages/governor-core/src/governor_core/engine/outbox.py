"""The engine's memory outbox and its publisher (architecture 7.5 and 8, plan 4.3).

Every memory write goes through here. After each visit and after the run,
the engine turns the domain's distilled facts (``MemoryFact``) into
:class:`OutboxItem` values, each with its scope, its source hash and an
idempotency key ``<run_id>/<phase>/<seq>``, and stores them in a
:class:`MemoryOutbox` before anything is sent. The :class:`MemoryPublisher`
then delivers them to memory-service's ``remember`` through the gateway,
in the background, and retries with backoff, so a memory outage never fails
a run and no fact is lost while the outbox's volume survives.

- **One queue, one retry loop.** memory-service writes synchronously and
  answers an error when its store is down; the outbox is the only place a
  write waits (record 0040). An idempotency key is stored once, so a
  repeated ``add`` changes nothing, and a delivered key is never sent
  again, whatever memory-service answered (a triage drop, ``stored: false``,
  is delivered: plan 5.6).
- **A token per delivery.** Each batch of one run's items (one scope, one
  role) is sent under a fresh, short-lived engine token for that scope
  (:meth:`~governor_core.engine.tokens.VisitTokens.memory_token`), on the
  gateway's shared ``/mcp`` endpoint, which outlives the run's endpoint. The
  item stores the role and the scope claim, so a delivery after the run
  ended needs nothing else.
- **What is final.** A result with ``is_error`` and a refusal code that a
  retry cannot change (:data:`PERMANENT_REFUSALS`: bad arguments, a write
  the guard blocked, a token memory-service will not accept for writes) marks
  the item rejected. Everything else (the store, guard or triage unavailable,
  a transport error, the gateway refusing the call) is retried, until the
  item is older than ``max_age``; then it is rejected too, and logged.

The publisher is pure logic over ports: the outbox, the engine's tokens and
the tool sessions. The clock, the sleep and the jitter are injected.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Final, Protocol, Self, runtime_checkable

from pydantic import AwareDatetime, Field, HttpUrl, NonNegativeInt, SecretStr, model_validator

from governor_core.budget import utc_now
from governor_core.memory import (
    MAX_MEM_SCOPE,
    MAX_MEMORY_CONTENT,
    MEMORY_KIND_PATTERN,
    REMEMBER,
    SOURCE_HASH_PATTERN,
    check_evidence,
)
from governor_core.ports.tools import ToolSession, ToolSessionError
from governor_core.types.base import FrozenModel
from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolCall

if TYPE_CHECKING:
    from governor_core.engine.tokens import VisitTokens
    from governor_core.memory_policy import MemoryFact

__all__ = [
    "DEFAULT_MAX_AGE",
    "IDEMPOTENCY_KEY_PATTERN",
    "PERMANENT_REFUSALS",
    "Delivery",
    "InMemoryOutbox",
    "MemoryOutbox",
    "MemoryPublisher",
    "OutboxEntry",
    "OutboxError",
    "OutboxItem",
    "OutboxState",
    "idempotency_key",
    "memory_seq_base",
    "retry_delay",
]

_log = logging.getLogger(__name__)

IDEMPOTENCY_KEY_PATTERN: Final = r"^[A-Za-z0-9._:/-]{1,512}$"
"""``remember``'s ``idempotency_key`` (memory-service enforces the same pattern)."""

PERMANENT_REFUSALS: Final = frozenset(
    {"invalid_params", "unknown_tool", "no_memory_scope", "forbidden", "blocked"}
)
"""memory-service's refusal codes that no retry can change."""

DEFAULT_MAX_AGE: Final = timedelta(days=7)
"""How long an undelivered item is retried before it is rejected."""


def idempotency_key(run_id: str, phase: str, seq: int) -> str:
    """The outbox's key for a run's ``seq``-th fact, ``<run_id>/<phase>/<seq>``.

    ``phase`` is the visit's phase, or ``run`` for the facts of the whole run.
    """
    return f"{run_id}/{phase}/{seq}"


def memory_seq_base(started_at: datetime) -> int:
    """The first ``seq`` of a run attempt that started at ``started_at``: its microseconds
    since the epoch. Attempts of one run id never overlap (one active run at a
    time), and none writes a million facts a second, so their keys never collide."""
    return int(started_at.timestamp() * 1_000_000)


class OutboxError(Exception):
    """The outbox's storage failed (the volume is full, the database is unreadable)."""


class OutboxItem(FrozenModel):
    """One fact to remember, with everything its delivery needs.

    The arguments are checked against memory-service's limits here, so a
    policy's mistake fails as the engine stores the item, not as a write
    that is retried and refused for a week.
    """

    idempotency_key: str = Field(pattern=IDEMPOTENCY_KEY_PATTERN)
    run_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    """The engine role the delivery's token carries."""
    mem_scope: str = Field(min_length=1, max_length=MAX_MEM_SCOPE)
    """The ``mem_scope`` claim of the delivery's token: ``<domain>:<key>``."""
    source_hash: str | None = Field(default=None, pattern=SOURCE_HASH_PATTERN)
    kind: str = Field(pattern=MEMORY_KIND_PATTERN)
    content: str = Field(min_length=1, max_length=MAX_MEMORY_CONTENT)
    evidence: JsonObject = Field(default_factory=dict)
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _fits(self) -> Self:
        check_evidence(self.evidence)
        if not self.idempotency_key.startswith(f"{self.run_id}/"):
            raise ValueError("the idempotency key must start with the run id and a slash")
        return self

    @classmethod
    def of(
        cls,
        fact: MemoryFact,
        *,
        key: str,
        run_id: str,
        role: str,
        mem_scope: str,
        source_hash: str | None,
        created_at: datetime,
    ) -> OutboxItem:
        return cls(
            idempotency_key=key,
            run_id=run_id,
            role=role,
            mem_scope=mem_scope,
            source_hash=source_hash,
            kind=fact.kind,
            content=fact.content,
            evidence=fact.evidence,
            created_at=created_at,
        )

    def arguments(self) -> JsonObject:
        """``remember``'s arguments. The scope is not one: it is the token's."""
        arguments: JsonObject = {
            "content": self.content,
            "kind": self.kind,
            "evidence": dict(self.evidence),
            "idempotency_key": self.idempotency_key,
        }
        if self.source_hash is not None:
            arguments["source_hash"] = self.source_hash
        return arguments


class OutboxState(StrEnum):
    PENDING = "pending"
    DELIVERED = "delivered"
    """memory-service answered: stored, or dropped by triage (``stored: false``)."""
    REJECTED = "rejected"
    """Refused for good, or older than the outbox's ``max_age``."""


class OutboxEntry(FrozenModel):
    """An item and its delivery state."""

    item: OutboxItem
    state: OutboxState = OutboxState.PENDING
    attempts: NonNegativeInt = 0
    next_attempt_at: AwareDatetime
    last_error: str | None = None
    result: JsonObject | None = None
    """``remember``'s structured result, once delivered (its ``id``, ``stored`` and ``triage``)."""
    settled_at: AwareDatetime | None = None


@runtime_checkable
class MemoryOutbox(Protocol):
    """Where memory writes wait. Every method raises :class:`OutboxError` on a storage failure."""

    async def add(self, items: Sequence[OutboxItem]) -> None:
        """Store ``items`` durably, due now. A key already stored is left as it is."""
        ...

    async def due(self, now: datetime, limit: int) -> tuple[OutboxEntry, ...]:
        """Up to ``limit`` pending entries whose next attempt is due at ``now``, oldest first."""
        ...

    async def next_due(self) -> datetime | None:
        """When the earliest pending entry is due, or ``None`` with nothing pending."""
        ...

    async def delivered(self, key: str, result: JsonObject, at: datetime) -> None:
        """Mark ``key`` delivered with memory-service's result."""
        ...

    async def retry(self, key: str, error: str, next_attempt_at: datetime) -> None:
        """Count a failed attempt of ``key`` and schedule the next."""
        ...

    async def rejected(self, key: str, error: str, at: datetime) -> None:
        """Mark ``key`` rejected: it will not be sent again."""
        ...

    async def entry(self, key: str) -> OutboxEntry | None:
        """The entry of ``key``, in any state."""
        ...


class InMemoryOutbox:
    """A :class:`MemoryOutbox` in a dict: for tests and a bare engine (it does not survive a restart)."""

    def __init__(self) -> None:
        self._entries: dict[str, OutboxEntry] = {}

    async def add(self, items: Sequence[OutboxItem]) -> None:
        for item in items:
            if item.idempotency_key not in self._entries:
                self._entries[item.idempotency_key] = OutboxEntry(
                    item=item, next_attempt_at=item.created_at
                )

    async def due(self, now: datetime, limit: int) -> tuple[OutboxEntry, ...]:
        pending = [
            e
            for e in self._entries.values()
            if e.state is OutboxState.PENDING and e.next_attempt_at <= now
        ]
        pending.sort(key=lambda e: (e.item.created_at, e.item.idempotency_key))
        return tuple(pending[:limit])

    async def next_due(self) -> datetime | None:
        times = [
            e.next_attempt_at for e in self._entries.values() if e.state is OutboxState.PENDING
        ]
        return min(times, default=None)

    async def delivered(self, key: str, result: JsonObject, at: datetime) -> None:
        self._settle(key, OutboxState.DELIVERED, at, result=result)

    async def retry(self, key: str, error: str, next_attempt_at: datetime) -> None:
        entry = self._pending(key)
        if entry is not None:
            self._entries[key] = entry.model_copy(
                update={
                    "attempts": entry.attempts + 1,
                    "last_error": error,
                    "next_attempt_at": next_attempt_at,
                }
            )

    async def rejected(self, key: str, error: str, at: datetime) -> None:
        self._settle(key, OutboxState.REJECTED, at, error=error)

    async def entry(self, key: str) -> OutboxEntry | None:
        return self._entries.get(key)

    def _pending(self, key: str) -> OutboxEntry | None:
        entry = self._entries.get(key)
        return entry if entry is not None and entry.state is OutboxState.PENDING else None

    def _settle(
        self,
        key: str,
        state: OutboxState,
        at: datetime,
        *,
        result: JsonObject | None = None,
        error: str | None = None,
    ) -> None:
        entry = self._pending(key)
        if entry is None:
            return
        update: dict[str, object] = {
            "state": state,
            "attempts": entry.attempts + 1,
            "settled_at": at,
        }
        if result is not None:
            update["result"] = result
        if error is not None:
            update["last_error"] = error
        self._entries[key] = entry.model_copy(update=update)


def retry_delay(
    attempts: int,
    *,
    base: timedelta = timedelta(seconds=2),
    cap: timedelta = timedelta(minutes=5),
    jitter: float = 1.0,
) -> timedelta:
    """The wait before attempt ``attempts + 1``: exponential, capped, with full jitter.

    ``jitter`` is a number in ``[0, 1]`` from the caller's random source;
    the wait is that fraction of the capped exponential, at least ``base``.
    """
    ceiling = min(cap.total_seconds(), base.total_seconds() * 2 ** min(attempts, 30))
    return timedelta(seconds=max(base.total_seconds(), ceiling * jitter))


class Delivery(StrEnum):
    """What one delivery attempt came to."""

    DELIVERED = "delivered"
    RETRY = "retry"
    REJECTED = "rejected"


class _SessionFactory(Protocol):
    def open(
        self, endpoint: HttpUrl, token: SecretStr
    ) -> AbstractAsyncContextManager[ToolSession]: ...


type Sleep = Callable[[float], Awaitable[None]]


class MemoryPublisher:
    """Delivers the outbox's due items to memory-service through the gateway.

    ``endpoint`` is the gateway's shared MCP endpoint (``/mcp``), where
    memory-service is served for the engine's roles whatever runs exist.
    :meth:`deliver_due` makes one pass; :meth:`run` makes passes for ever,
    woken by :meth:`kick` (the engine calls it after each ``add``) or when
    the next retry is due, and never raises.
    """

    def __init__(
        self,
        outbox: MemoryOutbox,
        tokens: VisitTokens,
        sessions: _SessionFactory,
        endpoint: HttpUrl,
        *,
        batch: int = 20,
        idle: timedelta = timedelta(seconds=30),
        max_age: timedelta = DEFAULT_MAX_AGE,
        call_timeout: float = 30.0,
        clock: Callable[[], datetime] = utc_now,
        sleep: Sleep = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._outbox = outbox
        self._tokens = tokens
        self._sessions = sessions
        self._endpoint = endpoint
        self._batch = batch
        self._idle = idle
        self._max_age = max_age
        self._call_timeout = call_timeout
        self._clock = clock
        self._sleep = sleep
        self._jitter = jitter
        self._wake = asyncio.Event()

    def kick(self) -> None:
        """Deliver soon: new items are waiting."""
        self._wake.set()

    async def run(self) -> None:
        """Deliver for ever. Cancel the task to stop it."""
        while True:
            self._wake.clear()
            try:
                await self.deliver_due()
                wait = await self._until_next()
            except asyncio.CancelledError:
                raise
            except Exception:
                # The outbox itself (its volume) or the token issuer failed;
                # every item is still pending, so try again later.
                _log.exception("A memory outbox pass failed")
                wait = self._idle.total_seconds()
            await self._wait(wait)

    async def _until_next(self) -> float:
        nxt = await self._outbox.next_due()
        if nxt is None:
            return self._idle.total_seconds()
        seconds = (nxt - self._clock()).total_seconds()
        return min(max(seconds, 0.0), self._idle.total_seconds())

    async def _wait(self, seconds: float) -> None:
        if seconds <= 0:
            return
        waiter = asyncio.ensure_future(self._wake.wait())
        timer = asyncio.ensure_future(self._sleep(seconds))
        try:
            await asyncio.wait({waiter, timer}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (waiter, timer):
                if not task.done():
                    task.cancel()

    async def deliver_due(self) -> dict[Delivery, int]:
        """One pass over the due items: how many were delivered, retried and rejected."""
        counts = dict.fromkeys(Delivery, 0)
        due = await self._outbox.due(self._clock(), self._batch)
        groups: dict[tuple[str, str, str], list[OutboxEntry]] = {}
        for entry in due:
            item = entry.item
            groups.setdefault((item.run_id, item.role, item.mem_scope), []).append(entry)
        for (run_id, role, mem_scope), entries in groups.items():
            for outcome in await self._deliver_group(run_id, role, mem_scope, entries):
                counts[outcome] += 1
        if any(counts.values()):
            _log.info(
                "Memory outbox: %d delivered, %d to retry, %d rejected",
                counts[Delivery.DELIVERED],
                counts[Delivery.RETRY],
                counts[Delivery.REJECTED],
            )
        return counts

    async def _deliver_group(
        self, run_id: str, role: str, mem_scope: str, entries: Sequence[OutboxEntry]
    ) -> list[Delivery]:
        try:
            token = await self._tokens.memory_token(run_id=run_id, role=role, mem_scope=mem_scope)
            async with self._sessions.open(self._endpoint, token.token) as session:
                return [await self._deliver(session, entry) for entry in entries]
        except (ToolSessionError, OSError, TimeoutError) as exc:
            # The session failed (the gateway or memory-service is down, or a
            # denial while opening): every entry not yet settled waits.
            error = f"{type(exc).__name__}: {exc}"[:500]
            outcomes = []
            for entry in entries:
                current = await self._outbox.entry(entry.item.idempotency_key)
                if current is not None and current.state is OutboxState.PENDING:
                    outcomes.append(await self._fail(current, error))
            return outcomes

    async def _deliver(self, session: ToolSession, entry: OutboxEntry) -> Delivery:
        item = entry.item
        call = ToolCall(
            id=f"outbox-{item.idempotency_key}",
            name=str(REMEMBER),
            arguments=item.arguments(),
        )
        try:
            async with asyncio.timeout(self._call_timeout):
                result = await session.call_tool(call)
        except (ToolSessionError, TimeoutError) as exc:
            # A denial is a ToolSessionError too: a policy that refuses the
            # engine's write is a deployment fault, fixed by redeploying, so
            # the item waits for it rather than being lost.
            return await self._fail(entry, f"{type(exc).__name__}: {exc}"[:500])
        content = result.structured_content or {}
        if not result.is_error:
            await self._outbox.delivered(item.idempotency_key, dict(content), self._clock())
            if content.get("stored") is False:
                _log.info(
                    "Memory %s was not stored (triage: %s)",
                    item.idempotency_key,
                    content.get("triage"),
                )
            return Delivery.DELIVERED
        code = result.refusal_code
        error = f"{code or 'error'}: {result.text[:300]}"
        if code in PERMANENT_REFUSALS:
            _log.warning("Memory %s was refused for good: %s", item.idempotency_key, error)
            await self._outbox.rejected(item.idempotency_key, error, self._clock())
            return Delivery.REJECTED
        return await self._fail(entry, error)

    async def _fail(self, entry: OutboxEntry, error: str) -> Delivery:
        now = self._clock()
        key = entry.item.idempotency_key
        if now - entry.item.created_at >= self._max_age:
            _log.error("Memory %s is older than %s and is dropped: %s", key, self._max_age, error)
            await self._outbox.rejected(key, f"expired: {error}", now)
            return Delivery.REJECTED
        delay = retry_delay(entry.attempts, jitter=self._jitter())
        _log.warning("Memory %s not delivered (attempt %d): %s", key, entry.attempts + 1, error)
        await self._outbox.retry(key, error, now + delay)
        return Delivery.RETRY
