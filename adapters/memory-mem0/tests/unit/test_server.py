"""The Mem0 server: what it accepts, what it refuses, and how Mem0 is configured."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx2
import pytest
from mem0.memory import telemetry

from governor_memory_mem0.server import healthcheck
from governor_memory_mem0.server.memory import (
    NO_LLM_URL,
    TelemetryOnError,
    build_memory,
    mem0_config,
)
from governor_memory_mem0.server.settings import Mem0ServerSettings


def post(http: httpx2.AsyncClient, path: str, body: object) -> httpx2.Response:
    return asyncio.run(http.post(path, json=body))


ADD = {"messages": [{"role": "user", "content": "scaling helps"}], "user_id": "u1"}


def test_an_add_then_a_search_answer_in_mem0s_shapes(mem0_http: httpx2.AsyncClient) -> None:
    added = post(mem0_http, "/memories", {**ADD, "metadata": {"k": "v"}, "infer": False})
    assert added.status_code == 200, added.text
    [memory] = added.json()["results"]
    assert memory["memory"] == "scaling helps" and memory["event"] == "ADD"

    found = post(
        mem0_http,
        "/search",
        {"query": "scaling", "filters": {"user_id": "u1"}, "top_k": 5, "threshold": 0.0},
    )
    assert found.status_code == 200, found.text
    [hit] = found.json()["results"]
    assert hit["id"] == memory["id"] and hit["metadata"] == {"k": "v"}


@pytest.mark.parametrize(
    "body",
    [
        {**ADD, "infer": True},
        {**ADD, "agent_id": "a1"},
        {**ADD, "messages": []},
        {**ADD, "messages": [{"role": "system", "content": "x"}]},
        {"messages": ADD["messages"]},
    ],
    ids=["inference", "unknown-field", "no-message", "not-a-user-message", "no-user-id"],
)
def test_an_add_outside_the_subset_is_refused(
    mem0_http: httpx2.AsyncClient, body: dict[str, object]
) -> None:
    assert post(mem0_http, "/memories", body).status_code == 400


def test_a_request_mem0_rejects_is_a_400(mem0_http: httpx2.AsyncClient) -> None:
    # Mem0 refuses whitespace inside an entity id.
    response = post(mem0_http, "/memories", {**ADD, "user_id": "two words"})
    assert response.status_code == 400
    search = {"query": "x", "filters": {"agent_id": "a"}, "top_k": 1, "threshold": 0.0}
    assert post(mem0_http, "/search", {**search, "filters": {}}).status_code == 400
    assert post(mem0_http, "/search", {**search, "threshold": 2}).status_code == 400


def test_health_answers_ok(mem0_http: httpx2.AsyncClient) -> None:
    response = asyncio.run(mem0_http.get("/healthz"))
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_mem0_gets_no_key_and_no_reachable_llm(tmp_path: Path) -> None:
    config = mem0_config(Mem0ServerSettings(data_dir=str(tmp_path)))
    assert config["llm"]["config"]["openai_base_url"] == NO_LLM_URL
    assert NO_LLM_URL.startswith("https://") and ".invalid/" in NO_LLM_URL
    assert config["embedder"]["provider"] == "fastembed"
    assert config["vector_store"]["config"]["path"] == str(tmp_path / "qdrant")
    assert config["history_db_path"] == str(tmp_path / "history.db")
    # Nothing that looks like a provider key anywhere in the configuration.
    text = json.dumps(config)
    assert "sk-" not in text and "OPENAI_API_KEY" not in text


def test_the_server_refuses_to_start_with_telemetry_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(telemetry, "MEM0_TELEMETRY", True)
    with pytest.raises(TelemetryOnError):
        build_memory(Mem0ServerSettings(data_dir=str(tmp_path)))


def test_the_probe_fails_with_nothing_listening(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVERNOR_PORT", "9")
    assert healthcheck.main() == 1


@pytest.mark.parametrize("body", [b"not json", b"\xff\xfe"])
def test_a_body_that_is_not_json_is_a_400(mem0_http: httpx2.AsyncClient, body: bytes) -> None:
    for path in ("/memories", "/search", "/memories/filter"):
        response = asyncio.run(mem0_http.post(path, content=body))
        assert response.status_code == 400, (path, response.text)


def test_the_filter_route_lists_by_metadata_without_scores(mem0_http: httpx2.AsyncClient) -> None:
    for content, tag in (("alpha", "a"), ("beta", "b")):
        assert (
            post(
                mem0_http,
                "/memories",
                {
                    **ADD,
                    "messages": [{"role": "user", "content": content}],
                    "metadata": {"tag": tag},
                },
            ).status_code
            == 200
        )
    found = post(
        mem0_http, "/memories/filter", {"filters": {"user_id": "u1", "tag": "b"}, "top_k": 5}
    )
    assert found.status_code == 200, found.text
    assert [m["memory"] for m in found.json()["results"]] == ["beta"]
    assert (
        post(mem0_http, "/memories/filter", {"filters": {"tag": "b"}, "top_k": 5}).status_code
        == 400
    )
