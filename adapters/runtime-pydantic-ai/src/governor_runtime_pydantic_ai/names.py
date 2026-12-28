"""Tool names on the model's wire.

The gateway's tools have qualified ``target/tool`` names (architecture 7.2),
but model providers accept only ``[A-Za-z0-9_-]``, up to 128 characters, so
each visit maps its tools to such names (``target__tool``, any other
character as ``_``) and back. The mapping is the one ``governor-llm-anthropic``
uses, so the mock provider (``governor_testkit.mock_llm``) and the
gateway's logs see the same wire names from both runtimes.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

__all__ = ["QUALIFIED_NAME", "ToolNames"]

QUALIFIED_NAME = "mr_governor_tool"
"""The tool definition's metadata key that holds the tool's qualified name
(``target/tool``), so a model adapter can map a wire name back without
guessing. Pydantic AI never sends a tool's metadata to a model."""

_WIRE_NAME_MAX = 128
_NOT_WIRE = re.compile(r"[^A-Za-z0-9_-]")


def _wire_name(name: str) -> str:
    wire = _NOT_WIRE.sub("_", name.replace("/", "__"))
    if len(wire) > _WIRE_NAME_MAX:
        digest = hashlib.sha256(name.encode()).hexdigest()[:8]
        wire = f"{wire[: _WIRE_NAME_MAX - 9]}_{digest}"
    return wire


class ToolNames:
    """The two-way map between one visit's tool names and the model's wire names."""

    def __init__(self, names: Iterable[str]) -> None:
        self._to_wire: dict[str, str] = {}
        self._from_wire: dict[str, str] = {}
        for name in names:
            wire = base = _wire_name(name)
            n = 2
            while wire in self._from_wire:
                suffix = f"_{n}"
                wire = f"{base[: _WIRE_NAME_MAX - len(suffix)]}{suffix}"
                n += 1
            self._to_wire[name] = wire
            self._from_wire[wire] = name

    def to_wire(self, name: str) -> str:
        return self._to_wire.get(name) or _wire_name(name)

    def from_wire(self, wire: str) -> str:
        """The visit's name for ``wire``; a name the visit did not offer comes back as is."""
        return self._from_wire.get(wire, wire)
