"""Which assistant turns G3 screened (review finding 4).

"Assistant turns are left to G3" must not trust the role label: the worker
writes it, so text it labels ``assistant`` could be anything. The response
webhook records the hash of each response it let through, under the visit's
``sub``, and the request webhook skips G1 only for assistant text whose hash
it recorded for the same ``sub``. Anything else labelled ``assistant`` is
screened like any other untrusted text.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

__all__ = ["AssistantLedger"]


def _digest(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", "surrogatepass")).hexdigest()


class AssistantLedger:
    """Hashes of screened responses per ``sub``; bounded per ``sub`` and in ``sub`` count."""

    def __init__(self, *, max_subs: int, max_per_sub: int) -> None:
        self._max_subs = max_subs
        self._max_per_sub = max_per_sub
        self._subs: OrderedDict[str, OrderedDict[str, None]] = OrderedDict()

    def record(self, sub: str, text: str) -> None:
        if not text.strip():
            return
        hashes = self._subs.pop(sub, None) or OrderedDict()
        hashes[_digest(text)] = None
        hashes.move_to_end(_digest(text))
        while len(hashes) > self._max_per_sub:
            hashes.popitem(last=False)
        self._subs[sub] = hashes
        while len(self._subs) > self._max_subs:
            self._subs.popitem(last=False)

    def screened(self, sub: str | None, text: str) -> bool:
        if sub is None:
            return False
        hashes = self._subs.get(sub)
        return hashes is not None and _digest(text) in hashes

    def release(self, sub: str) -> None:
        self._subs.pop(sub, None)
