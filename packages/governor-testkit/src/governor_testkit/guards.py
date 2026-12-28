"""Guards for tests that do not exercise a guard point.

Guard ports have no off mode: every composition that needs a guard must be
given one. A test that is not about the guard injects :class:`AllowingGuard`
explicitly, so the choice to pass everything is visible in the test and never
a default in production code.
"""

from __future__ import annotations

from governor_core.ports.guard import Allow, GuardInput, Verdict

__all__ = ["AllowingGuard"]


class AllowingGuard:
    """Allows every item and records what it was asked. For tests only."""

    def __init__(self) -> None:
        self.seen: list[GuardInput] = []

    async def check(self, input: GuardInput) -> Verdict:
        self.seen.append(input)
        return Allow()
