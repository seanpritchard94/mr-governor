"""The guard chain (architecture 7.6, plan 6.1): Chain of Responsibility over ``Guard``.

A :class:`GuardChain` runs its links in order, cheap to expensive. Each link
is one guard with its identity (name, version and calibration record), its
mode and its own timeout:

- **Verdict cache.** A link's verdict is cached under the guard point, the
  link's name, version and calibration record, and the hash of the content
  the link saw (:func:`verdict_key`). The same item is therefore screened once
  per guard point however many turns repeat it, a verdict from one point
  never answers another, and recalibrating a guard (a new calibration record
  or version) retires only that guard's verdicts. Failures are never cached.
- **Mode applies when a verdict is acted on.** Every link runs and its
  verdict is recorded (:class:`GuardOutcome`). Only an ``enforce`` link's
  verdict is acted on: its ``block`` ends the chain, and its ``redact``
  replaces the content the later links see. A ``shadow`` link blocks and
  redacts nothing. The cached verdict is the raw one, so promoting a guard
  from shadow to enforce re-screens nothing.
- **Fails closed.** A link that raises, overruns its timeout, returns
  something that is not a verdict, or finds the chain's latency budget
  already spent gets a ``block`` verdict, acted on like any other. There is no
  empty chain: an allow-everything chain would be an "off" mode
  (architecture principle 5).
- **Latency budget.** The chain has a total budget as well as each link's
  timeout, and a caller may pass a tighter deadline that several chains share
  (one webhook request screens many items).

The chain is itself a :class:`~governor_core.ports.guard.Guard`, whose
:meth:`GuardChain.check` returns the verdict acted on.

**Verdicts as span events** (architecture 7.6, plan 6.4): a caller that
screens under a ``GUARD`` span records each link's outcome on it with
:func:`verdict_event`, so shadow verdicts show in Phoenix. An event carries
the guard's identity, its verdict's kind, a block's reason (which names a
rule, never the matched text), whether it was acted on, cached or failed, and
the content's length and hash prefix, never the content.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol, runtime_checkable

from pydantic import Field, NonNegativeFloat

from governor_core.ports.guard import Allow, Block, Guard, GuardInput, GuardPoint, Redact, Verdict
from governor_core.types.base import FrozenModel
from governor_core.types.json import JsonValue

__all__ = [
    "GUARD_VERDICT_EVENT",
    "ChainResult",
    "GuardAttr",
    "GuardChain",
    "GuardLink",
    "GuardMode",
    "GuardOutcome",
    "InMemoryVerdictCache",
    "VerdictCache",
    "verdict_event",
    "verdict_key",
]

_log = logging.getLogger(__name__)


class GuardMode(StrEnum):
    """Whether a link's verdict is acted on (architecture 7.6, "Rollout")."""

    SHADOW = "shadow"
    """Recorded, never acted on. Every new guard starts here."""

    ENFORCE = "enforce"
    """Recorded and acted on."""


@dataclass(frozen=True, slots=True)
class GuardLink:
    """One guard in a chain, with what identifies its verdicts.

    ``calibration`` names the calibration record the guard's thresholds come
    from (plan 5.4), where it has one. ``cacheable`` is false for a guard whose
    verdict depends on more than the content (its metadata, the time).
    """

    name: str
    guard: Guard
    version: str = "1"
    calibration: str | None = None
    mode: GuardMode = GuardMode.SHADOW
    timeout_seconds: float = 1.0
    cacheable: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a guard link needs a name")
        if not self.version:
            raise ValueError(f"guard link {self.name!r} needs a version")
        if self.timeout_seconds <= 0:
            raise ValueError(f"guard link {self.name!r} needs a positive timeout")


class GuardOutcome(FrozenModel):
    """What one link said about one item, and whether the chain acted on it."""

    guard: str
    version: str
    calibration: str | None
    mode: GuardMode
    verdict: Verdict
    acted: bool
    """Whether the verdict changed the result: an enforced block or redaction."""
    cached: bool
    failed: bool
    """The link raised, timed out or had no budget left; ``verdict`` is the fail-closed block."""
    elapsed_seconds: NonNegativeFloat


class ChainResult(FrozenModel):
    """The verdict acted on, and every link's outcome in order."""

    point: GuardPoint
    verdict: Verdict
    outcomes: tuple[GuardOutcome, ...] = Field(min_length=1)

    @property
    def blocked(self) -> bool:
        return isinstance(self.verdict, Block)


@runtime_checkable
class VerdictCache(Protocol):
    """Verdicts by :func:`verdict_key`. A cache may forget any entry at any time."""

    def get(self, key: str) -> Verdict | None: ...

    def put(self, key: str, verdict: Verdict) -> None: ...


class InMemoryVerdictCache:
    """A bounded least-recently-used cache, local to one process."""

    def __init__(self, max_entries: int = 100_000) -> None:
        if max_entries < 1:
            raise ValueError("a verdict cache needs room for at least one entry")
        self._max = max_entries
        self._entries: OrderedDict[str, Verdict] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> Verdict | None:
        verdict = self._entries.get(key)
        if verdict is not None:
            self._entries.move_to_end(key)
        return verdict

    def put(self, key: str, verdict: Verdict) -> None:
        self._entries[key] = verdict
        self._entries.move_to_end(key)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)


def verdict_key(point: GuardPoint, link: GuardLink, content: str) -> str:
    """The cache key of ``link``'s verdict on ``content`` at ``point``."""
    digest = hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()
    identity = json.dumps([point.value, link.name, link.version, link.calibration, digest])
    return hashlib.sha256(identity.encode()).hexdigest()


_VERDICT_TYPES = (Allow, Redact, Block)


class GuardChain:
    """Runs guards in order; the first enforced ``block`` wins. A ``Guard`` itself."""

    def __init__(
        self,
        links: Sequence[GuardLink],
        *,
        cache: VerdictCache,
        budget_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not links:
            raise ValueError("a guard chain needs at least one guard: there is no off mode")
        names = [link.name for link in links]
        if len(set(names)) != len(names):
            raise ValueError(f"guard link names must be distinct: {names}")
        if budget_seconds <= 0:
            raise ValueError("a guard chain needs a positive latency budget")
        self._links = tuple(links)
        self._cache = cache
        self._budget = budget_seconds
        self._clock = clock

    @property
    def links(self) -> tuple[GuardLink, ...]:
        return self._links

    async def check(self, input: GuardInput) -> Verdict:
        return (await self.screen(input)).verdict

    async def screen(self, input: GuardInput, *, deadline: float | None = None) -> ChainResult:
        """Screen ``input``. ``deadline`` is a time on the chain's clock, shared by several screens."""
        end = self._clock() + self._budget
        if deadline is not None:
            end = min(end, deadline)
        content = input.content
        outcomes: list[GuardOutcome] = []
        for link in self._links:
            outcome = await self._run(link, input, content, end)
            outcomes.append(outcome)
            if not outcome.acted:
                continue
            if isinstance(outcome.verdict, Block):
                return ChainResult(
                    point=input.point, verdict=outcome.verdict, outcomes=tuple(outcomes)
                )
            if isinstance(outcome.verdict, Redact):
                content = outcome.verdict.content
        verdict: Verdict = Allow() if content == input.content else Redact(content=content)
        return ChainResult(point=input.point, verdict=verdict, outcomes=tuple(outcomes))

    async def _run(
        self, link: GuardLink, input: GuardInput, content: str, end: float
    ) -> GuardOutcome:
        started = self._clock()
        key = verdict_key(input.point, link, content) if link.cacheable else None
        cached = self._cache.get(key) if key is not None else None
        failed = False
        if cached is not None:
            verdict: Verdict = cached
        else:
            remaining = end - started
            if remaining <= 0:
                verdict, failed = Block(reason=f"guard {link.name}: latency budget spent"), True
            else:
                verdict, failed = await self._check(link, input, content, remaining)
            if not failed and key is not None:
                self._cache.put(key, verdict)
        enforced = link.mode is GuardMode.ENFORCE
        acted = enforced and (
            isinstance(verdict, Block)
            or (isinstance(verdict, Redact) and verdict.content != content)
        )
        return GuardOutcome(
            guard=link.name,
            version=link.version,
            calibration=link.calibration,
            mode=link.mode,
            verdict=verdict,
            acted=acted,
            cached=cached is not None,
            failed=failed,
            elapsed_seconds=max(self._clock() - started, 0.0),
        )

    @staticmethod
    async def _check(
        link: GuardLink, input: GuardInput, content: str, remaining: float
    ) -> tuple[Verdict, bool]:
        item = input if content == input.content else input.model_copy(update={"content": content})
        scope = asyncio.timeout(min(link.timeout_seconds, remaining))
        try:
            async with scope:
                verdict = await link.guard.check(item)
        except TimeoutError:
            if scope.expired():
                return Block(reason=f"guard {link.name}: timed out"), True
            _log.warning("guard %s raised TimeoutError", link.name, exc_info=True)
            return Block(reason=f"guard {link.name}: failed"), True
        except Exception:
            # Fail closed, whatever the error. The detail stays in the log: a
            # verdict's reason may reach the client.
            _log.warning("guard %s failed", link.name, exc_info=True)
            return Block(reason=f"guard {link.name}: failed"), True
        # A guard is typed to return a verdict, but it is a plug-in: check.
        checked: object = verdict
        if not isinstance(checked, _VERDICT_TYPES):
            _log.warning("guard %s returned %r, not a verdict", link.name, type(verdict))
            return Block(reason=f"guard {link.name}: returned no verdict"), True
        return verdict, False


GUARD_VERDICT_EVENT: Final = "guard.verdict"
"""The span event that records one link's outcome on one item (plan 6.4)."""


class GuardAttr:
    """Attribute names of ``GUARD`` spans and their ``guard.verdict`` events."""

    SUB: Final = "governor.guard.sub"
    """The token subject the screened content belongs to (the gateway sets it)."""
    HOOK: Final = "governor.guard.hook"
    """Which hook asked: ``webhook.request``, ``webhook.response``, ``mcp.request``, ..."""
    ITEMS: Final = "governor.guard.items"
    BLOCKED: Final = "governor.guard.blocked"
    REDACTED: Final = "governor.guard.redacted"
    POINT: Final = "governor.guard.point"
    GUARD: Final = "governor.guard.name"
    VERSION: Final = "governor.guard.version"
    CALIBRATION: Final = "governor.guard.calibration"
    MODE: Final = "governor.guard.mode"
    VERDICT: Final = "governor.guard.verdict"
    """``allow``, ``redact`` or ``block``: the link's raw verdict, before its mode."""
    REASON: Final = "governor.guard.reason"
    ACTED: Final = "governor.guard.acted"
    CACHED: Final = "governor.guard.cached"
    FAILED: Final = "governor.guard.failed"
    ELAPSED_MS: Final = "governor.guard.elapsed_ms"
    CHARS: Final = "governor.guard.chars"
    CONTENT_HASH: Final = "governor.guard.content_hash"
    """The first 16 hex digits of the item's SHA-256: joins repeats, reveals nothing."""


def verdict_event(point: GuardPoint, content: str, outcome: GuardOutcome) -> dict[str, JsonValue]:
    """The attributes of one ``guard.verdict`` event: metadata only, never the content."""
    verdict = outcome.verdict
    return {
        GuardAttr.POINT: point.value,
        GuardAttr.GUARD: outcome.guard,
        GuardAttr.VERSION: outcome.version,
        GuardAttr.CALIBRATION: outcome.calibration,
        GuardAttr.MODE: outcome.mode.value,
        GuardAttr.VERDICT: verdict.kind,
        GuardAttr.REASON: verdict.reason if isinstance(verdict, Block) else None,
        GuardAttr.ACTED: outcome.acted,
        GuardAttr.CACHED: outcome.cached,
        GuardAttr.FAILED: outcome.failed,
        GuardAttr.ELAPSED_MS: round(outcome.elapsed_seconds * 1000, 3),
        GuardAttr.CHARS: len(content),
        GuardAttr.CONTENT_HASH: hashlib.sha256(content.encode()).hexdigest()[:16],
    }
