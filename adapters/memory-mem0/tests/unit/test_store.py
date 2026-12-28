"""The adapter: translation, scope checks, idempotency and failures."""

from __future__ import annotations

import asyncio
import json

import httpx2
import pytest

from governor_core.ports.memory import (
    MEMORY_PORT,
    MemoryItem,
    MemoryQuery,
    MemoryStoreDownError,
    MemoryUnavailableError,
    item_id,
)
from governor_core.registry import AdapterOptionsError, Registry
from governor_memory_mem0 import Mem0MemoryStore, mem0_user_id
from governor_memory_mem0.store import META_EVIDENCE, META_ITEM_ID, META_SCOPE


def item(content: str, key: str, *, scope: str = "ds:a", kind: str = "lesson") -> MemoryItem:
    return MemoryItem(
        scope=scope,
        kind=kind,
        content=content,
        idempotency_key=key,
        evidence={"phase": "Cleaning", "rows": 3, "columns": ["age", "id"]},
        source_hash="c0ffee",
    )


def test_an_item_round_trips_with_its_evidence_and_source_hash(
    mem0_store: Mem0MemoryStore,
) -> None:
    stored = item("age uses '?' as a null marker", "run-1/EDA/1")

    async def go() -> tuple[str, list[MemoryItem]]:
        new_id = await mem0_store.add(stored)
        hits = await mem0_store.search(MemoryQuery(scope="ds:a", text="null marker"))
        return new_id, [h.item for h in hits]

    new_id, items = asyncio.run(go())
    assert new_id == item_id("run-1/EDA/1")
    assert items == [stored]


def test_idempotency_holds_for_a_new_store_on_the_same_server(
    mem0_store: Mem0MemoryStore, mem0_http: httpx2.AsyncClient
) -> None:
    again = Mem0MemoryStore("http://mem0", mem0_http)

    async def go() -> tuple[str, str, int]:
        first = await mem0_store.add(item("scaling helps", "run-1/EDA/1"))
        second = await again.add(item("scaling helps", "run-1/EDA/1"))
        hits = await again.search(MemoryQuery(scope="ds:a", text="scaling", k=10))
        return first, second, len(hits)

    assert asyncio.run(go()) == (item_id("run-1/EDA/1"),) * 2 + (1,)


def test_concurrent_writes_of_one_key_store_it_once(mem0_store: Mem0MemoryStore) -> None:
    async def go() -> tuple[set[str], int]:
        ids = await asyncio.gather(*(mem0_store.add(item("x y", "k")) for _ in range(5)))
        hits = await mem0_store.search(MemoryQuery(scope="ds:a", text="x y", k=10))
        return set(ids), len(hits)

    assert asyncio.run(go()) == ({item_id("k")}, 1)


def test_scopes_that_mem0_would_trim_alike_stay_apart(mem0_store: Mem0MemoryStore) -> None:
    async def go() -> list[str]:
        await mem0_store.add(item("scaling helps", "k1", scope="ds:a"))
        await mem0_store.add(item("scaling helps", "k2", scope=" ds:a "))
        await mem0_store.add(item("scaling helps", "k3", scope="ds a"))
        hits = await mem0_store.search(MemoryQuery(scope="ds:a", text="scaling"))
        return [h.item.idempotency_key for h in hits]

    assert asyncio.run(go()) == ["k1"]
    assert mem0_user_id("ds:a") != mem0_user_id(" ds:a ")


def test_an_item_of_only_whitespace_is_stored_once(mem0_store: Mem0MemoryStore) -> None:
    # The idempotency check searches by the item's id, never by a blank text.
    first = asyncio.run(mem0_store.add(item("   ", "k-blank")))
    assert asyncio.run(mem0_store.add(item("   ", "k-blank"))) == first == item_id("k-blank")


def test_a_blank_query_recalls_nothing(mem0_store: Mem0MemoryStore) -> None:
    asyncio.run(mem0_store.add(item("scaling helps", "k1")))
    assert asyncio.run(mem0_store.search(MemoryQuery(scope="ds:a", text="  "))) == ()


def test_the_threshold_drops_weak_hits(mem0_http: httpx2.AsyncClient) -> None:
    strict = Mem0MemoryStore("http://mem0", mem0_http, threshold=0.5)

    async def go() -> list[str]:
        await strict.add(item("scaling helps the linear model", "near"))
        await strict.add(item("resampling broke stacking", "far"))
        hits = await strict.search(MemoryQuery(scope="ds:a", text="scaling linear model"))
        return [h.item.idempotency_key for h in hits]

    assert asyncio.run(go()) == ["near"]


# ----- answers the store must not trust ------------------------------------------------


def _found(scope: str, key: str, **meta: object) -> dict[str, object]:
    metadata = {
        META_ITEM_ID: item_id(key),
        META_SCOPE: scope,
        "governor_kind": "lesson",
        "governor_idempotency_key": key,
        META_EVIDENCE: {},
        **meta,
    }
    return {"id": "uuid", "memory": "text", "score": 0.9, "metadata": metadata}


def _store_answering(results: list[dict[str, object]]) -> Mem0MemoryStore:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"results": results})

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return Mem0MemoryStore("http://mem0", http)


def test_hits_from_another_scope_or_not_ours_are_dropped() -> None:
    results: list[dict[str, object]] = [
        _found("ds:other", "k1"),
        _found("ds:a", "k2", **{META_ITEM_ID: "mem-forged"}),
        {"id": "uuid", "memory": "foreign", "score": 0.5, "metadata": {"kind": "x"}},
        {"id": "uuid", "memory": "no metadata"},
        _found("ds:a", "k3"),
        _found("ds:a", "k3"),
    ]
    hits = asyncio.run(_store_answering(results).search(MemoryQuery(scope="ds:a", text="t")))
    assert [h.item.idempotency_key for h in hits] == ["k3"]


def test_a_hit_for_another_user_id_is_dropped() -> None:
    found = {**_found("ds:a", "k1"), "user_id": mem0_user_id("ds:other")}
    hits = asyncio.run(_store_answering([found]).search(MemoryQuery(scope="ds:a", text="t")))
    assert hits == ()


def test_the_requests_carry_the_scope_kinds_and_k() -> None:
    sent: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json={"results": []})

    store = Mem0MemoryStore(
        "http://mem0/", httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )
    query = MemoryQuery(scope="ds:a", text="t", kinds=frozenset({"warning", "lesson"}), k=3)
    asyncio.run(store.search(query))
    assert sent == [
        {
            "query": "t",
            "filters": {
                "user_id": mem0_user_id("ds:a"),
                "governor_kind": {"in": ["lesson", "warning"]},
            },
            "top_k": 3,
            "threshold": 0.0,
        }
    ]


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(500, json={"detail": "boom"}),
        httpx2.Response(400, json={"detail": "bad"}),
        httpx2.Response(200, content=b"not json"),
        httpx2.Response(200, json={"results": "nope"}),
    ],
)
def test_a_failed_or_unreadable_answer_is_unavailable(response: httpx2.Response) -> None:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: response))
    store = Mem0MemoryStore("http://mem0", http)
    with pytest.raises(MemoryUnavailableError):
        asyncio.run(store.search(MemoryQuery(scope="ds:a", text="t")))
    with pytest.raises(MemoryUnavailableError):
        asyncio.run(store.add(item("x", "k")))


def test_an_unreachable_server_is_unavailable() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    store = Mem0MemoryStore(
        "http://mem0", httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )
    with pytest.raises(MemoryStoreDownError, match="unreachable"):
        asyncio.run(store.add(item("x", "k")))


def test_an_add_that_stores_nothing_is_unavailable() -> None:
    with pytest.raises(MemoryUnavailableError, match="stored nothing"):
        asyncio.run(_store_answering([]).add(item("x", "k")))


def test_the_loader_builds_the_store_and_refuses_unknown_options() -> None:
    store = Registry(MEMORY_PORT).create("mem0", {"base_url": "https://mem0:8443"})
    assert isinstance(store, Mem0MemoryStore)
    with pytest.raises(AdapterOptionsError):
        Registry(MEMORY_PORT).create("mem0", {"base_url": "https://mem0:8443", "api_key": "x"})
    with pytest.raises(AdapterOptionsError):
        Registry(MEMORY_PORT).create("mem0", {"base_url": "https://mem0:8443", "threshold": 2})
