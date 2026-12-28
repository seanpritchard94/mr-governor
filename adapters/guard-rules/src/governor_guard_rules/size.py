"""``SizeLimitGuard``: block content longer than a limit.

The first link of a chain (architecture 7.6): it costs a length, and it
keeps an oversized item (a huge README, one long string in a tool result)
from reaching the slower links at all, which would otherwise spend the
request's latency budget on it and block anyway. The limit counts
characters (code points), the unit every later guard sees.

It bounds one item, as the caller cuts them: guard-service screens a
webhook fragment, or one string of a tool call's arguments or result, as an
item. A result made of many small strings passes it string by string; the
request's latency budget, which fails closed, is what bounds that.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, PositiveInt

from governor_core.ports.guard import Allow, Block, GuardInput, Verdict

__all__ = ["SizeLimitGuard", "SizeLimitSettings"]


class SizeLimitSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_chars: PositiveInt
    """The longest content allowed, in characters. No default: each point sets its own."""


class SizeLimitGuard:
    def __init__(self, settings: SizeLimitSettings) -> None:
        self.settings = settings

    async def check(self, input: GuardInput) -> Verdict:
        size, limit = len(input.content), self.settings.max_chars
        if size > limit:
            return Block(reason=f"content is {size} characters, over the limit of {limit}")
        return Allow()
