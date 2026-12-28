"""Provenance for the guard service (architecture 7.6, plan 6.1).

For each visit, the engine registers the text of every instruction section it
wrote from trusted inputs (:attr:`~governor_core.types.messages.Source.INSTRUCTION`:
the domain's prompts, goal and metric lines, data-size guidance, the fixed
frame of a backtrack directive) under the visit's token ``sub``. The guard
service removes those texts wherever they appear in a request and screens
everything else as untrusted. The engine releases them when the visit ends.

The engine trusts these sections because it wrote them; their ``source``
label is the engine's own, not the worker's. The worker never registers
anything: the guard service is not on its network (plan 2.5).

Registration can only *reduce* screening of text the engine itself wrote.
Without it (:class:`NoProvenance`, or a registration that failed) every
section is screened, which costs false positives and latency but opens
nothing, so a failed registration is logged and the visit goes on.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from governor_core.types.messages import Section, Source

__all__ = ["NoProvenance", "ProvenanceRegistrar", "trusted_texts"]


@runtime_checkable
class ProvenanceRegistrar(Protocol):
    async def register(
        self, sub: str, sections: Sequence[str], expires_at: datetime | None
    ) -> None:
        """Register the visit's trusted section texts; replaces an earlier registration for ``sub``."""
        ...

    async def release(self, sub: str) -> None:
        """Forget the visit's sections. Idempotent."""
        ...


class NoProvenance:
    """Registers nothing, so the guard service screens every section."""

    async def register(
        self, sub: str, sections: Sequence[str], expires_at: datetime | None
    ) -> None:
        pass

    async def release(self, sub: str) -> None:
        pass


def trusted_texts(sections: Sequence[Section]) -> tuple[str, ...]:
    """The texts of the engine-written instruction sections, in order, without repeats."""
    seen: dict[str, None] = {}
    for section in sections:
        if section.source is Source.INSTRUCTION and section.text.strip():
            seen.setdefault(section.text, None)
    return tuple(seen)
