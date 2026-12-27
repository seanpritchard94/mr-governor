"""Check that tool arguments which name ledger entries name ones that exist.

Ported from GOVERNOR's ``security/sanitizer.py``. GOVERNOR checked the
argument names ``dataset``, ``model`` and ``test_data``, which are
data-science names. Here a parameter model marks its reference fields with
the :data:`LedgerRef` type instead (or ``LedgerRef | None``), so each domain
says which of its arguments are references. The error keeps GOVERNOR's
message: the closest keys by edit distance, then every key. As in GOVERNOR,
which checked the arguments the caller sent, only a field the caller set is
checked: a default (such as ``test_data="test_data"``) may name a key that
does not exist yet, and the tool decides what its absence means.
"""

from __future__ import annotations

import types
import typing
from collections.abc import Iterable
from difflib import get_close_matches
from functools import cache
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, Field

__all__ = [
    "InvalidObjectRefError",
    "LedgerRef",
    "LedgerRefMarker",
    "ledger_ref_fields",
    "suggest_keys",
    "validate_object_refs",
]


class LedgerRefMarker:
    """Annotation metadata that marks a field as naming a ledger key."""

    def __repr__(self) -> str:
        return "LedgerRefMarker()"


_MARKER = LedgerRefMarker()

LedgerRef = Annotated[str, _MARKER, Field(min_length=1, json_schema_extra={"x-ledger-ref": True})]
"""A tool argument that names an existing ledger key (an object reference)."""


class InvalidObjectRefError(Exception):
    """A tool argument names a ledger key that does not exist."""

    def __init__(self, param: str, value: str, message: str) -> None:
        self.param = param
        self.value = value
        super().__init__(message)


class _KeySource(Protocol):
    async def list_keys(self) -> list[str]: ...


def suggest_keys(missing: str, available: Iterable[str]) -> list[str]:
    """Up to three keys closest to ``missing`` by edit distance."""
    return get_close_matches(missing, list(available), n=3, cutoff=0.5)


# Any: annotations are arbitrary typing forms, walked structurally.
def _marked(annotation: Any) -> bool:
    if isinstance(annotation, typing.TypeAliasType):
        return _marked(annotation.__value__)
    if typing.get_origin(annotation) is Annotated:
        base, *metadata = typing.get_args(annotation)
        return any(isinstance(m, LedgerRefMarker) for m in metadata) or _marked(base)
    origin = typing.get_origin(annotation)
    if origin is typing.Union or origin is types.UnionType:
        return any(_marked(arg) for arg in typing.get_args(annotation))
    return False


@cache
def ledger_ref_fields(model: type[BaseModel]) -> tuple[str, ...]:
    """The fields of ``model`` typed :data:`LedgerRef` (or a union holding it)."""
    found: list[str] = []
    for name, field in model.model_fields.items():
        if any(isinstance(m, LedgerRefMarker) for m in field.metadata) or _marked(field.annotation):
            found.append(name)
    return tuple(found)


async def validate_object_refs(params: BaseModel, ledger: _KeySource) -> None:
    """Raise :class:`InvalidObjectRefError` if a reference field the caller set names no ledger key."""
    fields = [name for name in ledger_ref_fields(type(params)) if name in params.model_fields_set]
    if not fields:
        return
    key_set = set(await ledger.list_keys())
    for name in fields:
        value = getattr(params, name)
        if isinstance(value, str) and value not in key_set:
            suggestions = suggest_keys(value, sorted(key_set))
            hint = f" Did you mean: {suggestions}?" if suggestions else ""
            raise InvalidObjectRefError(
                name,
                value,
                f"Parameter {name!r} references {value!r} which does not exist in the "
                f"ledger.{hint} Available: {sorted(key_set)}",
            )
