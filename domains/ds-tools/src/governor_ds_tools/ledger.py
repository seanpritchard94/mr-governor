"""The ledger interface ds-tools' tool functions use.

GOVERNOR's tools took its ``StateLedger`` and used only ``get``, ``put``
and ``list_keys``. Here they take this protocol, which three things
satisfy: the kit's :class:`~governor_mcp_kit.ledger.LedgerHandle` (every
call in the server, whose writes commit together when the call succeeds),
the kit's :class:`~governor_mcp_kit.ledger.StateLedger` (tests), and
:class:`DictLedger` (a child job's copy of the ledger).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

__all__ = ["DictLedger", "Ledger"]

# Any, throughout: ledger values are arbitrary Python objects (frames, models, numbers).


class Ledger(Protocol):
    """Single-value object store. ``put(key, None)`` is the idiom for clearing a key."""

    async def get(self, key: str) -> Any:
        """The value for ``key``. Raises :class:`KeyError` if absent."""
        ...

    async def put(self, key: str, value: Any) -> None:
        """Store ``value`` under ``key``, replacing any prior value."""
        ...

    async def list_keys(self) -> list[str]:
        """Every key with a stored value."""
        ...


class DictLedger:
    """A ledger over a dict that records what was written (a child job's ledger)."""

    def __init__(self, values: Mapping[str, Any] | None = None) -> None:
        self._values: dict[str, Any] = dict(values or {})
        self.writes: dict[str, Any] = {}

    async def get(self, key: str) -> Any:
        return self._values[key]

    async def put(self, key: str, value: Any) -> None:
        self._values[key] = value
        self.writes[key] = value

    async def list_keys(self) -> list[str]:
        return list(self._values)
