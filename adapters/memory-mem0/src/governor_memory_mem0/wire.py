"""The part of Mem0's REST API that the adapter and the infra/mem0 server share.

The shapes are those of Mem0 2.2.1's own REST server (``server/main.py`` in
the Mem0 repository): ``POST /memories`` takes ``messages``, ``user_id``,
``metadata`` and ``infer`` and answers ``{"results": [...]}`` with each new
memory's ``id``, ``memory`` and ``event``; ``POST /search`` takes ``query``,
``filters``, ``top_k`` and ``threshold`` and answers ``{"results": [...]}``
with each memory's ``id``, ``memory``, ``score``, ``user_id`` and
``metadata``. Only these fields are used.

One route is not Mem0's: ``POST /memories/filter`` takes ``filters`` and
``top_k`` and answers like ``/search``, without scores, from Mem0's
``get_all(filters=...)``. Mem0's REST server lists memories only by entity
id; the adapter needs a lookup by metadata that no similarity score can
hide (its idempotency check).

Requests are ours, so they forbid unknown fields: a field the server does
not support fails loudly instead of being dropped. Responses are Mem0's, so
they ignore fields they do not name (CLAUDE.md, Type Safety).
"""

from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

from governor_core.types.json import JsonObject

__all__ = [
    "ADD_PATH",
    "FILTER_PATH",
    "HEALTH_PATH",
    "SEARCH_PATH",
    "AddRequest",
    "AddResponse",
    "AddedMemory",
    "FilterRequest",
    "FoundMemory",
    "Message",
    "SearchRequest",
    "SearchResponse",
]

ADD_PATH: Final = "/memories"
SEARCH_PATH: Final = "/search"
FILTER_PATH: Final = "/memories/filter"
"""Not Mem0's: memories that match a filter, unscored (Mem0's ``get_all``)."""
HEALTH_PATH: Final = "/healthz"
"""Not Mem0's: the infra/mem0 server's own probe."""


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Response(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class Message(_Request):
    role: Literal["user"] = "user"
    content: str = Field(min_length=1)


class AddRequest(_Request):
    """``infer`` is always false: the server stores the text as given, with no
    LLM (decision record 0029)."""

    messages: list[Message] = Field(min_length=1, max_length=1)
    user_id: str = Field(min_length=1)
    metadata: JsonObject = Field(default_factory=dict)
    infer: Literal[False] = False


class AddedMemory(_Response):
    id: str
    memory: str | None = None
    event: str | None = None


class AddResponse(_Response):
    results: list[AddedMemory]


class SearchRequest(_Request):
    query: str = Field(min_length=1)
    filters: JsonObject
    """Must hold ``user_id``; the other keys match metadata (Mem0's filter syntax)."""
    top_k: NonNegativeInt
    threshold: float = Field(ge=0.0, le=1.0)


class FilterRequest(_Request):
    filters: JsonObject
    """Must hold ``user_id``, as for :class:`SearchRequest`."""
    top_k: PositiveInt


class FoundMemory(_Response):
    id: str
    memory: str
    score: float | None = None
    user_id: str | None = None
    metadata: JsonObject | None = None


class SearchResponse(_Response):
    results: list[FoundMemory]
