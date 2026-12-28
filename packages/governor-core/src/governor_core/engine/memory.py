"""The engine's side of memory: priming at phase start, and writes through the outbox (plan 4.3).

Architecture 7.5: "the core owns storage and timing, and the domain owns
meaning". :class:`EngineMemory` is the timing. The domain's
:class:`~governor_core.memory_policy.MemoryPolicy` decides what to recall,
what to keep and how recalled items read; this module decides when, and
moves the items:

- **Priming.** At each phase start the engine asks the policy for a
  priming query, recalls through the gateway (``memory/recall_memory`` on
  the run's endpoint) under a short-lived engine token for the run's scope,
  parses the ``items`` as :class:`~governor_core.memory_policy.RecalledMemory`
  and has the policy render them. :func:`~governor_core.memory_policy.check_rendered`
  runs on every render; if it finds recalled text outside a memory section,
  the memory sections are dropped. The sections go last in the phase's system
  prompt, framed as data, and the items are recorded in the phase span's input.
- **Writes.** After each visit (``distill_phase``, with the visit's final
  trigger and directive) and after the run (``distill_run``, with
  ``finalize``'s outcome), the facts become :class:`~governor_core.engine.outbox.OutboxItem`
  values with the run's scope claim, its source hash and the key
  ``<run_id>/<phase>/<seq>`` (``run`` for the run's own facts), and are
  stored in the outbox. The publisher delivers them in the background.

**Memory fails open** (principle 5): a run with no memory scope recalls and
writes nothing; a policy that raises, a recall that fails or is refused, and
an outbox that cannot store are logged, and the run goes on without memory.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

from pydantic import HttpUrl, SecretStr, ValidationError

from governor_core.budget import utc_now
from governor_core.engine.outbox import (
    MemoryOutbox,
    MemoryPublisher,
    OutboxItem,
    idempotency_key,
)
from governor_core.memory import RECALL_MEMORY, MemoryScope
from governor_core.memory_policy import (
    MemoryFact,
    MemoryPolicy,
    MemoryRenderError,
    PhaseMemoryContext,
    RecalledMemory,
    RunMemoryContext,
    check_rendered,
)
from governor_core.ports.tools import ToolSession
from governor_core.types.json import JsonObject, JsonValue
from governor_core.types.messages import Section
from governor_core.types.tools import ToolCall

if TYPE_CHECKING:
    from governor_core.engine.tokens import VisitTokens

__all__ = ["RUN_FACTS_LABEL", "EngineMemory", "Priming"]

_log = logging.getLogger(__name__)

RUN_FACTS_LABEL = "run"
"""The phase part of the idempotency key of a run's own facts (``<run_id>/run/<seq>``)."""


class _SessionFactory(Protocol):
    def open(
        self, endpoint: HttpUrl, token: SecretStr
    ) -> AbstractAsyncContextManager[ToolSession]: ...


@dataclass(frozen=True, slots=True)
class Priming:
    """What priming added to a phase: its prompt sections and the items they came from."""

    sections: tuple[Section, ...] = ()
    recalled: tuple[RecalledMemory, ...] = ()

    def span_view(self) -> list[JsonValue]:
        """The recalled items as the phase span's input records them."""
        return [
            {
                "id": item.id,
                "kind": item.kind,
                "content": item.content,
                "source_hash": item.source_hash,
                "score": item.score,
            }
            for item in self.recalled
        ]


class EngineMemory:
    """Priming and outbox writes for one domain. Built by the workflow engine."""

    def __init__(
        self,
        *,
        policy: MemoryPolicy,
        domain: str,
        role: str,
        tokens: VisitTokens,
        sessions: _SessionFactory,
        outbox: MemoryOutbox | None,
        publisher: MemoryPublisher | None,
        recall_timeout: float = 15.0,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._policy = policy
        self._domain = domain
        self._role = role
        self._tokens = tokens
        self._sessions = sessions
        self._outbox = outbox
        self._publisher = publisher
        self._recall_timeout = recall_timeout
        self._clock = clock

    # ----- priming ---------------------------------------------------------------

    async def prime(
        self,
        *,
        run_id: str,
        endpoint: HttpUrl,
        phase: str,
        goal: str | None,
        scope: MemoryScope | None,
    ) -> Priming:
        """Recall for ``phase`` and render what came back. Never raises."""
        if scope is None:
            return Priming()
        try:
            query = self._policy.priming_query(phase, goal)
        except Exception:
            _log.exception("The memory policy's priming query failed for %s", phase)
            return Priming()
        if query is None:
            return Priming()
        arguments: JsonObject = {"query": query.text, "k": query.k}
        if query.kinds:
            arguments["kinds"] = list[JsonValue](sorted(query.kinds))
        try:
            recalled = await self._recall(run_id, endpoint, scope, arguments)
        except Exception as exc:
            # Recall fails open: the phase runs without memory.
            _log.warning("Priming recall for %s failed: %s: %s", phase, type(exc).__name__, exc)
            return Priming()
        if not recalled:
            return Priming()
        try:
            sections = self._policy.render(phase, recalled, scope)
            check_rendered(sections, recalled)
        except MemoryRenderError as exc:
            _log.warning("Dropping the memory sections of %s: %s", phase, exc)
            return Priming(recalled=recalled)
        except Exception:
            _log.exception("The memory policy's render failed for %s", phase)
            return Priming(recalled=recalled)
        return Priming(sections=tuple(sections), recalled=recalled)

    async def _recall(
        self, run_id: str, endpoint: HttpUrl, scope: MemoryScope, arguments: JsonObject
    ) -> tuple[RecalledMemory, ...]:
        token = await self._tokens.memory_token(
            run_id=run_id, role=self._role, mem_scope=scope.claim(self._domain)
        )
        call = ToolCall(id=f"prime-{run_id}", name=str(RECALL_MEMORY), arguments=arguments)
        async with asyncio.timeout(self._recall_timeout):
            async with self._sessions.open(endpoint, token.token) as session:
                result = await session.call_tool(call)
        if result.is_error:
            raise RuntimeError(f"recall_memory answered an error: {result.text[:300]}")
        items = (result.structured_content or {}).get("items", [])
        if not isinstance(items, list):
            raise RuntimeError("recall_memory's items are not a list")
        recalled: list[RecalledMemory] = []
        for raw in items:
            try:
                recalled.append(RecalledMemory.model_validate(raw))
            except ValidationError as exc:
                _log.warning("Skipping a recalled item that does not parse: %s", exc)
        return tuple(recalled)

    # ----- writes ------------------------------------------------------------------

    async def remember_phase(
        self, context: PhaseMemoryContext, scope: MemoryScope | None, next_seq: int
    ) -> int:
        """Distill the visit and store its facts in the outbox. Returns the next ``seq``."""
        if scope is None or self._outbox is None:
            return next_seq
        try:
            facts = self._policy.distill_phase(context)
        except Exception:
            _log.exception("The memory policy could not distill %s", context.phase)
            return next_seq
        return await self._store(context.run_id, context.phase, facts, scope, next_seq)

    async def remember_run(
        self, context: RunMemoryContext, scope: MemoryScope | None, next_seq: int
    ) -> int:
        """Distill the finished run and store its facts in the outbox. Returns the next ``seq``."""
        if scope is None or self._outbox is None:
            return next_seq
        try:
            facts = self._policy.distill_run(context)
        except Exception:
            _log.exception("The memory policy could not distill run %s", context.run_id)
            return next_seq
        return await self._store(context.run_id, RUN_FACTS_LABEL, facts, scope, next_seq)

    @property
    def domain(self) -> str:
        return self._domain

    @property
    def writes(self) -> bool:
        """Whether facts can be stored: the engine has an outbox."""
        return self._outbox is not None

    async def enqueue(
        self,
        run_id: str,
        label: str,
        facts: Sequence[MemoryFact],
        scope: MemoryScope,
        first_seq: int,
    ) -> tuple[str, ...]:
        """Store ``facts`` in the outbox under ``<run_id>/<label>/<seq>`` and kick the publisher.

        Returns their keys. Unlike the run's own writes this raises: an
        import (plan 4.6) reports a failure rather than going on without it.
        A key the outbox already holds is left as it is.
        """
        if self._outbox is None:
            raise RuntimeError("the engine has no memory outbox")
        if not facts:
            return ()
        claim = scope.claim(self._domain)
        now = self._clock()
        items = [
            OutboxItem.of(
                fact,
                key=idempotency_key(run_id, label, first_seq + offset),
                run_id=run_id,
                role=self._role,
                mem_scope=claim,
                source_hash=scope.source_hash,
                created_at=now,
            )
            for offset, fact in enumerate(facts)
        ]
        await self._outbox.add(items)
        if self._publisher is not None:
            self._publisher.kick()
        return tuple(item.idempotency_key for item in items)

    async def _store(
        self,
        run_id: str,
        label: str,
        facts: Sequence[MemoryFact],
        scope: MemoryScope,
        next_seq: int,
    ) -> int:
        try:
            await self.enqueue(run_id, label, facts, scope, next_seq)
        except Exception:
            _log.exception(
                "Could not store %d memories of run %s in the outbox", len(facts), run_id
            )
        return next_seq + len(facts)
