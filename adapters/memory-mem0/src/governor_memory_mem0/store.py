"""``Mem0MemoryStore``: the ``MemoryStore`` port over Mem0's REST API (plan 4.5).

memory-service holds this store; it calls the Mem0 server of infra/mem0
over HTTPS (``wire`` has the shapes). Translation at the boundary:

- **Scope.** A memory scope becomes Mem0's ``user_id``: ``scope-`` and the
  scope's SHA-256, because Mem0 trims entity ids and refuses whitespace in
  them, and a scope is opaque text. The scope itself is stored in the
  metadata, and a hit whose stored scope is not the query's is dropped, so
  no answer from Mem0 can carry another scope's memory.
- **Items.** The content is the one message, stored with ``infer`` off, so
  Mem0 keeps the text as given and calls no LLM. The kind, the idempotency
  key, the item's id, the source hash and the evidence go in the metadata,
  and a hit is rebuilt from them. A hit without them is not one of ours and
  is dropped.
- **Ids.** Mem0 picks a random id per memory. The store answers with the
  core's ``item_id`` of the idempotency key instead, the id every store
  gives the item, so a ``CompositeMemoryStore`` gets one id from both of
  its stores.
- **Idempotency.** Mem0 has none, so before each write the store looks the
  item's id up in its scope (``/memories/filter``, Mem0's ``get_all`` by
  metadata, unscored, so no similarity threshold can hide it) and writes
  only if it is not there. Writes run one at a time in this store, so two writes with the
  same key cannot both miss: memory-service, the only writer, holds one
  store. A duplicate that got in anyway (two writers) is returned once.
- **Search.** Mem0's hybrid search (semantic, plus BM25 where the server
  has it), in the scope, with ``kinds`` as a metadata filter and at most
  ``k`` hits. ``threshold`` (default 0, so the nearest ``k`` come back, as
  the filesystem store answers) drops weaker hits. A blank query recalls
  nothing, since Mem0 needs text to embed.
- **Failures.** A transport error, a timeout, any non-2xx status and an
  unreadable reply are :class:`~governor_core.ports.memory.MemoryUnavailableError`,
  so memory-service answers with an error and the engine's outbox retries.
  A transport error or a timeout is its subtype ``MemoryStoreDownError``, so the
  migration's copy stops its pass instead of waiting out every item. The store
  does not retry (CLAUDE.md, Decorator).
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Final

import httpx2
from pydantic import BaseModel, ValidationError

from governor_core.ports.memory import (
    MemoryHit,
    MemoryItem,
    MemoryQuery,
    MemoryStoreDownError,
    MemoryUnavailableError,
    item_id,
)
from governor_core.types.json import JsonObject, JsonValue
from governor_memory_mem0.wire import (
    ADD_PATH,
    FILTER_PATH,
    SEARCH_PATH,
    AddRequest,
    AddResponse,
    FilterRequest,
    FoundMemory,
    Message,
    SearchRequest,
    SearchResponse,
)

__all__ = ["META_EVIDENCE", "META_ITEM_ID", "META_SCOPE", "Mem0MemoryStore", "mem0_user_id"]

META_ITEM_ID: Final = "governor_item_id"
META_SCOPE: Final = "governor_scope"
META_KIND: Final = "governor_kind"
META_KEY: Final = "governor_idempotency_key"
META_SOURCE_HASH: Final = "governor_source_hash"
META_EVIDENCE: Final = "governor_evidence"


def mem0_user_id(scope: str) -> str:
    """The Mem0 ``user_id`` that holds ``scope``'s memories."""
    return "scope-" + hashlib.sha256(scope.encode()).hexdigest()


class Mem0MemoryStore:
    """A ``MemoryStore`` on a Mem0 REST server at ``base_url``."""

    def __init__(self, base_url: str, http: httpx2.AsyncClient, *, threshold: float = 0.0) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self._base = base_url.rstrip("/")
        self._http = http
        self._threshold = threshold
        self._writes = asyncio.Lock()

    async def add(self, item: MemoryItem) -> str:
        new_id = item_id(item.idempotency_key)
        async with self._writes:
            if await self._stored(item, new_id):
                return new_id
            request = AddRequest(
                messages=[Message(content=item.content)],
                user_id=mem0_user_id(item.scope),
                metadata=_metadata(item, new_id),
            )
            response = await self._post(ADD_PATH, request, AddResponse)
            if not response.results:
                raise MemoryUnavailableError("Mem0 stored nothing for the item")
            return new_id

    async def search(self, query: MemoryQuery) -> tuple[MemoryHit, ...]:
        if not query.text.strip():
            return ()
        filters: JsonObject = {"user_id": mem0_user_id(query.scope)}
        if query.kinds:
            kinds: list[JsonValue] = [*sorted(query.kinds)]
            filters[META_KIND] = {"in": kinds}
        found = await self._search(query.text, filters, top_k=query.k, threshold=self._threshold)
        hits: list[MemoryHit] = []
        seen: set[str] = set()
        for memory in found:
            hit = _hit(memory, query.scope)
            if hit is None or hit.id in seen:
                continue
            if query.kinds and hit.item.kind not in query.kinds:
                continue
            seen.add(hit.id)
            hits.append(hit)
        return tuple(hits[: query.k])

    async def aclose(self) -> None:
        await self._http.aclose()

    # ----- the wire -----------------------------------------------------------------

    async def _stored(self, item: MemoryItem, new_id: str) -> bool:
        filters: JsonObject = {"user_id": mem0_user_id(item.scope), META_ITEM_ID: new_id}
        request = FilterRequest(filters=filters, top_k=1)
        found = (await self._post(FILTER_PATH, request, SearchResponse)).results
        return any(_hit(memory, item.scope) is not None for memory in found)

    async def _search(
        self, text: str, filters: JsonObject, *, top_k: int, threshold: float
    ) -> list[FoundMemory]:
        request = SearchRequest(query=text, filters=filters, top_k=top_k, threshold=threshold)
        return (await self._post(SEARCH_PATH, request, SearchResponse)).results

    async def _post[R: BaseModel](self, path: str, body: BaseModel, reply: type[R]) -> R:
        try:
            response = await self._http.post(self._base + path, json=body.model_dump(mode="json"))
        except httpx2.HTTPError as exc:
            raise MemoryStoreDownError(f"Mem0 is unreachable: {exc}") from exc
        if not response.is_success:
            raise MemoryUnavailableError(
                f"Mem0 answered {response.status_code} to {path}: {response.text[:200]}"
            )
        try:
            return reply.model_validate_json(response.content)
        except ValidationError as exc:
            raise MemoryUnavailableError(f"Mem0's reply to {path} is unreadable: {exc}") from exc


def _metadata(item: MemoryItem, new_id: str) -> JsonObject:
    metadata: JsonObject = {
        META_ITEM_ID: new_id,
        META_SCOPE: item.scope,
        META_KIND: item.kind,
        META_KEY: item.idempotency_key,
        META_EVIDENCE: dict(item.evidence),
    }
    if item.source_hash is not None:
        metadata[META_SOURCE_HASH] = item.source_hash
    return metadata


def _hit(memory: FoundMemory, scope: str) -> MemoryHit | None:
    """The hit ``memory`` is, if it is one of ours and in ``scope``."""
    meta = memory.metadata or {}
    found_id, found_scope, kind, key = (
        meta.get(name) for name in (META_ITEM_ID, META_SCOPE, META_KIND, META_KEY)
    )
    evidence = meta.get(META_EVIDENCE, {})
    source_hash: JsonValue = meta.get(META_SOURCE_HASH)
    if found_scope != scope or memory.user_id not in (None, mem0_user_id(scope)):
        return None
    if not (isinstance(found_id, str) and isinstance(kind, str) and isinstance(key, str)):
        return None
    if found_id != item_id(key) or not isinstance(evidence, dict):
        return None
    if source_hash is not None and not isinstance(source_hash, str):
        return None
    try:
        item = MemoryItem(
            scope=scope,
            kind=kind,
            content=memory.memory,
            evidence=evidence,
            idempotency_key=key,
            source_hash=source_hash,
        )
    except ValidationError:
        return None
    return MemoryHit(id=found_id, item=item, score=memory.score)
