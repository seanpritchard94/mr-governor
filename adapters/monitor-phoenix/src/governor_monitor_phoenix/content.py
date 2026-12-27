"""How much prompt and tool-result content the monitor may capture.

Ported from GOVERNOR's ``monitoring/content.py``. Traces can hold full
prompts, tool arguments and tool results, which is what an LLM judge needs
but is also large and possibly sensitive. The policy lives here, once, so
call sites never think about it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from governor_core.types.json import JsonValue

__all__ = ["CaptureContent", "ContentPolicy"]

# In ``truncated`` mode an LLM span keeps only the newest messages. Earlier
# turns are already recorded by the preceding LLM and tool spans, and
# re-sending the whole conversation on every span grows quadratically.
_TRUNCATED_TAIL_MESSAGES = 2


class CaptureContent(StrEnum):
    OFF = "off"
    TRUNCATED = "truncated"
    FULL = "full"


@dataclass(frozen=True, slots=True)
class ContentPolicy:
    """Decides what content survives into a span."""

    level: CaptureContent = CaptureContent.TRUNCATED
    max_chars: int = 2000

    def text(self, value: JsonValue) -> str | None:
        """Render ``value`` as text, or ``None`` when capture is off or there is nothing."""
        if self.level is CaptureContent.OFF or value is None:
            return None
        rendered = value if isinstance(value, str) else json.dumps(value, default=str)
        if self.level is CaptureContent.TRUNCATED and len(rendered) > self.max_chars:
            return rendered[: self.max_chars] + f"... [truncated, {len(rendered):,} chars total]"
        return rendered

    def tail[T](self, items: Sequence[T]) -> Sequence[T]:
        """The slice of a message list this policy keeps."""
        if self.level is CaptureContent.OFF:
            return ()
        if self.level is CaptureContent.TRUNCATED:
            return items[-_TRUNCATED_TAIL_MESSAGES:]
        return items
