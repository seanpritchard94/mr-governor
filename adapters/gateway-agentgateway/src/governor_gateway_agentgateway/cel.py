"""CEL fragments the compiled rules share.

Every value interpolated into an expression is a role name, a qualified tool
name or a tool name, and each of those is restricted to letters, digits and
``._-/`` by the policy model, so a JSON string literal is a valid CEL string
literal for it. :func:`string` still refuses anything else, so a widened name
pattern fails compilation instead of producing an injectable rule.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

__all__ = ["QUALIFIED_TOOL", "list_of", "string"]

QUALIFIED_TOOL = 'mcp.tool.target + "/" + mcp.tool.name'
"""The called or listed tool as ``target/tool``, the form roles use (decision record 0001)."""

_SAFE = re.compile(r"[A-Za-z0-9._/-]+")


def string(value: str) -> str:
    """``value`` as a CEL string literal."""
    if not _SAFE.fullmatch(value):
        raise ValueError(f"{value!r} cannot be placed in a CEL rule")
    return json.dumps(value)


def list_of(values: Iterable[str]) -> str:
    """A CEL list literal of the sorted, distinct ``values``."""
    return "[" + ", ".join(string(v) for v in sorted(set(values))) + "]"
