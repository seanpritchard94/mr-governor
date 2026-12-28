"""The ``MemoryPolicy`` interface: what a domain remembers and how it reads it back (plan 4.2).

Architecture 7.5: "the core owns storage and timing, and the domain owns
meaning". The engine (4.3) decides *when*: it recalls at each phase start,
distills after each visit and after the run, and sends the facts through its
outbox. The domain's ``MemoryPolicy`` decides *what*:

- the **scope**, returned by the engine policy's ``preflight`` on
  ``Proceed.memory_scope`` (:class:`~governor_core.memory.MemoryScope`),
  because only preflight sees the run's inputs;
- the **priming query** for a phase (:meth:`MemoryPolicy.priming_query`);
- the **facts** to distill from a finished visit and from a finished run
  (:meth:`MemoryPolicy.distill_phase`, :meth:`MemoryPolicy.distill_run`);
- how **recalled items render** in a prompt (:meth:`MemoryPolicy.render`).

Every method is pure: no tool calls and no I/O, so each is a plain function
of typed values, testable with no network. A fact is a draft: the outbox adds
the scope, the run's source hash and the idempotency key (``run_id/phase/seq``),
and memory-service redacts it before storing (G5).

**Memories are untrusted.** Earlier model output produced them, so the
render keeps every recalled text in a :attr:`Source.MEMORY` section, which
prompt assembly frames as data, and writes only fixed text of its own as
instructions. :func:`check_rendered` checks that, and the engine runs it on
every render (4.3).

Memory fails open (principle 5): :class:`NullMemoryPolicy` recalls, distills
and renders nothing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol, Self, runtime_checkable

from pydantic import Field, PositiveInt, model_validator

from governor_core.engine_policy import VisitRecord
from governor_core.events import ToolCalled
from governor_core.memory import (
    EVIDENCE_KEY_PATTERN,
    MAX_EVIDENCE_BYTES,
    MAX_MEMORY_CONTENT,
    MEMORY_KIND_PATTERN,
    SOURCE_HASH_PATTERN,
    MemoryScope,
)
from governor_core.ports.runtime import PhaseOutcome
from governor_core.types.base import FrozenModel
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject, JsonValue
from governor_core.types.messages import Section, Source

__all__ = [
    "MemoryFact",
    "MemoryPolicy",
    "MemoryRenderError",
    "NullMemoryPolicy",
    "PhaseMemoryContext",
    "PrimingQuery",
    "RecalledMemory",
    "RunMemoryContext",
    "check_rendered",
    "clip",
    "framed",
    "split_by_source",
]

_EVIDENCE_KEY = re.compile(EVIDENCE_KEY_PATTERN)


def clip(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` characters, ending in ``...`` when it was cut."""
    return text if len(text) <= limit else text[: max(limit - 3, 0)] + "..."


def _check_evidence(value: JsonValue) -> None:
    if isinstance(value, dict):
        for name, inner in value.items():
            if not _EVIDENCE_KEY.fullmatch(name):
                raise ValueError(f"evidence key {name[:40]!r} is not a short identifier")
            _check_evidence(inner)
    elif isinstance(value, list):
        for inner in value:
            _check_evidence(inner)


class MemoryFact(FrozenModel):
    """One fact a policy distilled, before the outbox scopes and keys it.

    It already fits ``remember``'s arguments (memory-service would refuse
    one that does not), so a policy's mistake fails here, in the engine,
    rather than as a write the outbox retries for ever.
    """

    kind: str = Field(pattern=MEMORY_KIND_PATTERN)
    content: str = Field(min_length=1, max_length=MAX_MEMORY_CONTENT)
    evidence: JsonObject = Field(default_factory=dict)
    """Where the fact came from (run, phase, visit, tools, metrics): keys are short identifiers."""

    @model_validator(mode="after")
    def _evidence_fits(self) -> Self:
        _check_evidence(self.evidence)
        if len(json.dumps(self.evidence)) > MAX_EVIDENCE_BYTES:
            raise ValueError(f"the evidence is over {MAX_EVIDENCE_BYTES} bytes as JSON")
        return self


class RecalledMemory(FrozenModel):
    """One item ``recall_memory`` returned (its ``items`` entries), in recall order."""

    id: str
    kind: str
    content: str
    evidence: JsonObject = Field(default_factory=dict)
    source_hash: str | None = None
    score: float | None = None


class PrimingQuery(FrozenModel):
    """What the engine asks ``recall_memory`` at a phase's start (4.3)."""

    text: str = Field(min_length=1, max_length=2000)
    kinds: frozenset[str] = frozenset()
    """Only these kinds; empty means every kind."""
    k: PositiveInt = Field(default=5, le=50)

    @model_validator(mode="after")
    def _kinds_fit(self) -> Self:
        bad = [kind for kind in self.kinds if not re.fullmatch(MEMORY_KIND_PATTERN, kind)]
        if bad:
            raise ValueError(f"not memory kinds: {sorted(bad)}")
        return self


# Plain dataclasses, like the engine policy's contexts: they carry events and
# outcomes by reference and are never serialized.


@dataclass(frozen=True, slots=True)
class PhaseMemoryContext:
    """A finished visit, as :meth:`MemoryPolicy.distill_phase` sees it."""

    run_id: str
    phase: str
    visit: int
    goal: str | None
    outcome: PhaseOutcome
    trigger: str
    """The visit's final trigger, after the engine policy's overrides."""
    directive: BacktrackDirective | None
    """The directive the visit left for the next one, after overrides."""
    success_trigger: str
    """The lifecycle's forward trigger, so a policy can tell a backtrack."""
    tool_events: tuple[ToolCalled, ...]
    """The visit's tool events, from the worker (untrusted, like everything a memory holds)."""
    history: tuple[VisitRecord, ...]
    """The visits before this one."""


@dataclass(frozen=True, slots=True)
class RunMemoryContext:
    """A finished run, as :meth:`MemoryPolicy.distill_run` sees it."""

    run_id: str
    goal: str | None
    termination_reason: str
    history: tuple[VisitRecord, ...]
    domain_outcome: JsonObject
    """What the engine policy's ``finalize`` returned."""
    tool_events: tuple[ToolCalled, ...] = ()
    """Every visit's tool events, as ``FinalizeContext.tool_events`` gives them."""


@runtime_checkable
class MemoryPolicy(Protocol):
    def priming_query(self, phase: str, goal: str | None) -> PrimingQuery | None:
        """What to recall when ``phase`` starts, or ``None`` to recall nothing."""
        ...

    def distill_phase(self, context: PhaseMemoryContext) -> tuple[MemoryFact, ...]:
        """The facts worth keeping from one finished visit."""
        ...

    def distill_run(self, context: RunMemoryContext) -> tuple[MemoryFact, ...]:
        """The facts worth keeping from the whole run, after ``finalize``."""
        ...

    def render(
        self, phase: str, recalled: Sequence[RecalledMemory], scope: MemoryScope
    ) -> tuple[Section, ...]:
        """Recalled items as prompt sections; nothing when ``recalled`` is empty.

        Every recalled text must stay in a :attr:`Source.MEMORY` section
        (:func:`check_rendered`).
        """
        ...


class NullMemoryPolicy:
    """Recalls, distills and renders nothing (memory fails open)."""

    def priming_query(self, phase: str, goal: str | None) -> PrimingQuery | None:
        return None

    def distill_phase(self, context: PhaseMemoryContext) -> tuple[MemoryFact, ...]:
        return ()

    def distill_run(self, context: RunMemoryContext) -> tuple[MemoryFact, ...]:
        return ()

    def render(
        self, phase: str, recalled: Sequence[RecalledMemory], scope: MemoryScope
    ) -> tuple[Section, ...]:
        return ()


# ----- Helpers for policies and the engine ---------------------------------------


def split_by_source(
    recalled: Iterable[RecalledMemory], source_hash: str | None
) -> tuple[tuple[RecalledMemory, ...], tuple[RecalledMemory, ...]]:
    """``(same_source, other)``: the items from this run's exact input first.

    Recall order (relevance) is kept within each group. With no
    ``source_hash`` nothing counts as the same source.
    """
    items = tuple(recalled)
    if source_hash is None or not re.fullmatch(SOURCE_HASH_PATTERN, source_hash):
        return (), items
    same = tuple(item for item in items if item.source_hash == source_hash)
    other = tuple(item for item in items if item.source_hash != source_hash)
    return same, other


def framed(intro: str, texts: Iterable[str], *, key: str) -> tuple[Section, ...]:
    """A fixed ``intro`` as an instruction, then each recalled text as its own memory section.

    ``intro`` must be the policy's own words: never interpolate recalled
    text into it. Nothing is returned when ``texts`` is empty.
    """
    items = tuple(texts)
    if not items:
        return ()
    return (
        Section(text=intro, source=Source.INSTRUCTION, key=key),
        *(Section(text=text, source=Source.MEMORY, key=key) for text in items),
    )


_MIN_NEEDLE = 8


class MemoryRenderError(Exception):
    """A render put recalled text where prompt assembly would not frame it as data."""


def check_rendered(sections: Iterable[Section], recalled: Iterable[RecalledMemory]) -> None:
    """Raise :class:`MemoryRenderError` if recalled text reached an unframed section.

    An instruction or gate section (:attr:`Source.presents_as_data` is
    false) may not contain any recalled item's content. Recalled content is
    checked whole, and line by line for multi-line items, so a render that
    quotes one line of an item into its own words is caught too. Texts
    shorter than eight characters are not checked.
    """
    needles: set[str] = set()
    for item in recalled:
        text = item.content.strip()
        candidates = [text, *(line.strip() for line in text.splitlines())]
        # Very short texts ("ok") would match ordinary words by chance.
        needles.update(c for c in candidates if len(c) >= _MIN_NEEDLE)
    for section in sections:
        if section.source.presents_as_data:
            continue
        for needle in needles:
            if needle in section.text:
                raise MemoryRenderError(
                    f"recalled text reached a {section.source.value} section "
                    f"({section.key or 'no key'}): {clip(needle, 60)!r}"
                )
