"""Mapping mr-governor's qualified tool names onto a provider's narrower alphabet."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

__all__ = ["ToolNames"]

_NOT_WIRE = re.compile(r"[^A-Za-z0-9_-]")
_DIGEST = 8


def wire_name(name: str, max_length: int) -> str:
    """``target/tool`` as ``target__tool``, other characters as ``_``, cut to fit."""
    wire = _NOT_WIRE.sub("_", name.replace("/", "__"))
    if len(wire) > max_length:
        digest = hashlib.sha256(name.encode()).hexdigest()[:_DIGEST]
        wire = f"{wire[: max_length - _DIGEST - 1]}_{digest}"
    return wire


class ToolNames:
    """The two-way map between one request's tool names and the provider's.

    Providers accept only ``[A-Za-z0-9_-]`` in a tool name, up to a protocol's
    ``max_length`` (128 for Anthropic Messages, 64 for OpenAI Chat). Names
    that collide after mapping get a numeric suffix. A name the request did
    not offer maps back unchanged, so the runtime refuses it as unknown.
    """

    def __init__(self, names: Iterable[str], *, max_length: int) -> None:
        if max_length <= _DIGEST + 1:
            raise ValueError(f"max_length must exceed {_DIGEST + 1}")
        self._max = max_length
        self._to_wire: dict[str, str] = {}
        self._from_wire: dict[str, str] = {}
        for name in names:
            if name in self._to_wire:
                continue
            wire = base = wire_name(name, max_length)
            n = 2
            while wire in self._from_wire:
                suffix = f"_{n}"
                wire = f"{base[: max_length - len(suffix)]}{suffix}"
                n += 1
            self._to_wire[name] = wire
            self._from_wire[wire] = name

    def to_wire(self, name: str) -> str:
        return self._to_wire.get(name) or wire_name(name, self._max)

    def from_wire(self, wire: str) -> str:
        return self._from_wire.get(wire, wire)
