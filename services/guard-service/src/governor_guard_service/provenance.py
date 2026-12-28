"""Provenance and the untrusted remainder (architecture 7.6, plan 6.1).

The engine registers, per visit ``sub``, the text of each instruction section
it wrote from trusted inputs (``governor_core.engine.provenance``). The guard
service removes those texts wherever they appear, in every turn but the
assistant's (review finding 3: a harness may move a section into the first
user message), and screens what is left as untrusted.

What is left is split at the cut points (review finding 5), so each fragment
between registered sections is its own item: a growing transcript then hits
the verdict cache for every fragment it has sent before, and a classifier
gets each new item rather than the whole transcript.

Sections shorter than ``min_chars`` are not registered. Stripping a short,
common string ("Begin.") from untrusted text would cut an injection into
pieces a classifier sees apart; a short trusted section is cheap to screen.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

__all__ = ["Fragment", "ProvenanceStore", "untrusted_fragments"]


@dataclass(frozen=True, slots=True)
class Fragment:
    """An untrusted span of a text: ``text[start:end]``, without surrounding whitespace."""

    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class _Entry:
    sections: tuple[str, ...]
    expires: float


class ProvenanceStore:
    """Registered sections by ``sub``, each registration bounded in time and the store in size."""

    def __init__(
        self,
        *,
        max_ttl_seconds: float,
        max_subs: int,
        min_chars: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_ttl = max_ttl_seconds
        self._max_subs = max_subs
        self._min_chars = min_chars
        self._clock = clock
        self._entries: OrderedDict[str, _Entry] = OrderedDict()

    def register(self, sub: str, sections: Sequence[str], ttl_seconds: float | None) -> int:
        """Replace ``sub``'s sections; returns how many were kept."""
        ttl = self._max_ttl if ttl_seconds is None else min(max(ttl_seconds, 0.0), self._max_ttl)
        kept = sorted(
            {s for s in sections if len(s.strip()) >= self._min_chars},
            key=lambda s: (-len(s), s),
        )
        self._entries.pop(sub, None)
        self._entries[sub] = _Entry(tuple(kept), self._clock() + ttl)
        while len(self._entries) > self._max_subs:
            self._entries.popitem(last=False)
        return len(kept)

    def release(self, sub: str) -> None:
        self._entries.pop(sub, None)

    def sections(self, sub: str | None) -> tuple[str, ...]:
        """``sub``'s sections, longest first; none for an unknown or expired ``sub``."""
        if sub is None:
            return ()
        entry = self._entries.get(sub)
        if entry is None:
            return ()
        if entry.expires <= self._clock():
            del self._entries[sub]
            return ()
        return entry.sections


def untrusted_fragments(text: str, sections: Sequence[str]) -> list[Fragment]:
    """The parts of ``text`` outside every occurrence of ``sections``, split at each cut.

    Sections are matched longest first, and an occurrence that overlaps one
    already cut is skipped, so a section that contains another is removed
    whole. Fragments that are only whitespace are dropped.
    """
    cuts: list[tuple[int, int]] = []
    for section in sorted(sections, key=len, reverse=True):
        if not section:
            continue
        start = text.find(section)
        while start != -1:
            end = start + len(section)
            if any(start < e and s < end for s, e in cuts):
                start = text.find(section, start + 1)
                continue
            cuts.append((start, end))
            start = text.find(section, end)
    cuts.sort()
    fragments: list[Fragment] = []
    position = 0
    for start, end in [*cuts, (len(text), len(text))]:
        fragment = _trimmed(text, position, start)
        if fragment is not None:
            fragments.append(fragment)
        position = max(position, end)
    return fragments


def _trimmed(text: str, start: int, end: int) -> Fragment | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start == end:
        return None
    return Fragment(start, end, text[start:end])
