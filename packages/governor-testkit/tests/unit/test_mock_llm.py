"""The mock provider on both wire protocols, through its own apps."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable

import httpx2
import pytest
from pydantic import ValidationError

from governor_testkit.mock_llm import (
    MockLlm,
    MockProtocol,
    MockScript,
    MockTurn,
    control_app,
    provider_app,
    resolve_tool,
    serve_provider,
)

KEY = "mock-key"
OPENAI_KEY = "mock-openai-key"
ANTHROPIC_PATH = "/v1/messages"
OPENAI_PATH = "/v1/chat/completions"

type Call = tuple[str, dict[str, object], dict[str, str]]
type MakeRequest = Callable[..., Call]


def _client(app: object, base: str) -> httpx2.AsyncClient:
    transport = httpx2.ASGITransport(app=app)  # type: ignore[arg-type]  # a Starlette app
    return httpx2.AsyncClient(transport=transport, base_url=base)


def _scenario(mock: MockLlm, script: object, *requests: Call) -> list[httpx2.Response]:
    async def go() -> list[httpx2.Response]:
        async with _client(control_app(mock), "http://control") as control:
            loaded = await control.put("/_mock/script", content=json.dumps(script))
            assert loaded.status_code == 200, loaded.text
        replies = []
        async with _client(provider_app(mock), "https://mock") as provider:
            for path, body, headers in requests:
                replies.append(await provider.post(path, json=body, headers=headers))
        return replies

    return asyncio.run(go())


SCRIPT = {
    "turns": [
        {"text": "noting", "calls": [{"name": "notes/add_note", "arguments": {"fact": 0}}]},
        {"calls": [{"name": "signal_transition", "arguments": {"trigger": "success"}}]},
    ]
}
TOOL_NAMES = ["notes__add_note", "signal_transition"]


def _anthropic(tools: list[str] = TOOL_NAMES, key: str | None = KEY, **headers: str) -> Call:
    body: dict[str, object] = {
        "model": "claude-haiku-4-5",
        "max_tokens": 10,
        "messages": [],
        "tools": [{"name": n, "input_schema": {"type": "object"}} for n in tools],
    }
    return ANTHROPIC_PATH, body, ({"x-api-key": key} if key else {}) | headers


def _openai(tools: list[str] = TOOL_NAMES, key: str | None = OPENAI_KEY) -> Call:
    body: dict[str, object] = {
        "model": "gpt-mock",
        "messages": [{"role": "user", "content": "go"}],
        "tools": [
            {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
            for n in tools
        ],
    }
    return OPENAI_PATH, body, ({"authorization": f"Bearer {key}"} if key else {})


def _mock() -> MockLlm:
    return MockLlm(api_key=KEY, openai_api_key=OPENAI_KEY)


# ----- Anthropic Messages ---------------------------------------------------------------


def test_anthropic_turns_are_sent_in_order_under_the_offered_wire_names() -> None:
    mock = _mock()
    first, second = _scenario(mock, SCRIPT, _anthropic(), _anthropic())
    body = first.json()
    assert first.status_code == 200
    assert body["stop_reason"] == "tool_use"
    assert body["content"][0] == {"type": "text", "text": "noting"}
    assert body["content"][1]["name"] == "notes__add_note"
    assert body["content"][1]["input"] == {"fact": 0}
    assert body["usage"] == {"input_tokens": 100, "output_tokens": 20}
    assert second.json()["content"][0]["name"] == "signal_transition"
    state = mock.state()
    assert state.remaining == 0
    assert [c.protocol for c in state.calls] == [MockProtocol.ANTHROPIC] * 2
    assert [c.had_provider_key for c in state.calls] == [True, True]


def test_anthropic_call_without_the_provider_key_is_refused() -> None:
    mock = _mock()
    [reply] = _scenario(mock, SCRIPT, _anthropic(key=None))
    assert reply.status_code == 401
    assert reply.json()["type"] == "error"
    assert mock.state().remaining == 2
    assert mock.state().calls[0].had_provider_key is False


def test_a_caller_token_must_not_reach_the_anthropic_provider() -> None:
    mock = _mock()
    [reply] = _scenario(mock, SCRIPT, _anthropic(authorization="Bearer phase-token"))
    assert reply.status_code == 400
    assert mock.state().calls[0].had_caller_token is True
    assert mock.state().remaining == 2


# ----- OpenAI Chat Completions ----------------------------------------------------------


def test_openai_turns_come_back_as_chat_completions() -> None:
    mock = _mock()
    first, second = _scenario(mock, SCRIPT, _openai(), _openai())
    assert first.status_code == 200, first.text
    choice = first.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "noting"
    [tool_call] = choice["message"]["tool_calls"]
    assert tool_call["type"] == "function"
    assert tool_call["function"]["name"] == "notes__add_note"
    assert json.loads(tool_call["function"]["arguments"]) == {"fact": 0}
    assert first.json()["usage"] == {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
    }
    assert second.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == (
        "signal_transition"
    )
    assert [c.protocol for c in mock.state().calls] == [MockProtocol.OPENAI] * 2


def test_an_openai_text_turn_stops_without_tool_calls() -> None:
    mock = _mock()
    [reply] = _scenario(mock, {"turns": [{"text": "done"}]}, _openai())
    choice = reply.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert "tool_calls" not in choice["message"]


def test_openai_needs_its_own_key_as_the_bearer() -> None:
    mock = _mock()
    missing, phase_token, anthropic_key = _scenario(
        mock, SCRIPT, _openai(key=None), _openai(key="phase-token"), _openai(key=KEY)
    )
    assert missing.status_code == 401
    assert missing.json()["error"]["type"] == "authentication_error"
    assert phase_token.status_code == 401
    assert anthropic_key.status_code == 401
    calls = mock.state().calls
    assert [c.had_provider_key for c in calls] == [False, False, False]
    assert [c.had_caller_token for c in calls] == [False, True, True]
    assert mock.state().remaining == 2


def test_the_openai_key_defaults_to_the_anthropic_key() -> None:
    mock = MockLlm(api_key=KEY)
    [reply] = _scenario(mock, SCRIPT, _openai(key=KEY))
    assert reply.status_code == 200


# ----- Both ---------------------------------------------------------------------------


@pytest.mark.parametrize("make", [_anthropic, _openai])
def test_a_tool_not_offered_and_an_exhausted_script_are_refused(make: MakeRequest) -> None:
    mock = _mock()
    only_notes = ["notes__add_note"]
    first, second, third = _scenario(mock, SCRIPT, make(only_notes), make(only_notes), make())
    assert first.status_code == 200
    assert second.status_code == 400  # signal_transition was not offered
    assert "signal_transition" in second.text
    assert third.status_code == 200  # the refused turn was kept for the next call
    assert mock.state().remaining == 0
    fourth = _scenario_without_reload(mock, make())
    assert fourth.status_code == 400
    assert "exhausted" in fourth.text


def test_an_unoffered_call_is_sent_under_the_runtime_name() -> None:
    """A model that names a tool it was not offered, so the gateway's refusal can be tested."""
    script = {
        "turns": [
            {"calls": [{"name": "notes/forbidden", "unoffered": True}]},
            {"calls": [{"name": "signal_transition", "unoffered": True}]},
        ]
    }
    strayed, offered = _scenario(_mock(), script, _anthropic(), _anthropic())
    assert strayed.status_code == 200
    assert strayed.json()["content"][0]["name"] == "notes/forbidden"
    assert offered.json()["content"][0]["name"] == "signal_transition", "offered names still win"


def _scenario_without_reload(mock: MockLlm, request: Call) -> httpx2.Response:
    async def go() -> httpx2.Response:
        path, body, headers = request
        async with _client(provider_app(mock), "https://mock") as provider:
            return await provider.post(path, json=body, headers=headers)

    return asyncio.run(go())


@pytest.mark.parametrize("make", [_anthropic, _openai])
def test_an_error_turn_answers_with_its_status_and_is_consumed(make: MakeRequest) -> None:
    mock = _mock()
    script = {
        "turns": [
            {"error": {"status": 529, "kind": "overloaded_error", "message": "Overloaded"}},
            {"text": "back"},
        ]
    }
    failed, recovered = _scenario(mock, script, make(), make())
    assert failed.status_code == 529
    assert failed.json()["error"]["type"] == "overloaded_error"  # the same path on both wires
    assert recovered.status_code == 200
    assert [c.status for c in mock.state().calls] == [529, 200]


@pytest.mark.parametrize(
    ("stop", "anthropic", "openai"),
    [("max_tokens", "max_tokens", "length"), ("refusal", "refusal", "content_filter")],
)
def test_a_scripted_stop_reason_maps_to_each_wire(stop: str, anthropic: str, openai: str) -> None:
    mock = _mock()
    script = {"turns": [{"text": "cut", "stop": stop}, {"text": "cut", "stop": stop}]}
    a, o = _scenario(mock, script, _anthropic(), _openai())
    assert a.json()["stop_reason"] == anthropic
    assert o.json()["choices"][0]["finish_reason"] == openai


def test_an_unreadable_request_is_refused_and_recorded_nowhere() -> None:
    mock = _mock()
    [reply] = _scenario(mock, SCRIPT, (OPENAI_PATH, {"messages": []}, {}))
    assert reply.status_code == 400
    assert mock.state().calls == ()


def test_a_bad_script_is_refused_by_the_control_api() -> None:
    async def go() -> httpx2.Response:
        async with _client(control_app(_mock()), "http://control") as control:
            return await control.put(
                "/_mock/script",
                content=json.dumps({"turns": [{"text": "x", "error": {"status": 500}}]}),
            )

    assert asyncio.run(go()).status_code == 422


def test_turn_rules() -> None:
    with pytest.raises(ValidationError):
        MockTurn.model_validate({"stop": "tool_use"})
    with pytest.raises(ValidationError):
        MockTurn.model_validate({"error": {"status": 200}})
    assert MockTurn(text="x").stop_reason == "end_turn"


@pytest.mark.parametrize(
    ("name", "offered", "expected"),
    [
        ("notes/add_note", ("notes__add_note",), "notes__add_note"),
        ("notes/add_note", ("notes/add_note",), "notes/add_note"),
        ("ds-tools/get.stats", ("ds-tools__get_stats",), "ds-tools__get_stats"),
        ("signal_transition", ("signal_transition",), "signal_transition"),
        ("notes/add_note", ("notes_add_note",), None),
    ],
)
def test_resolve_tool(name: str, offered: tuple[str, ...], expected: str | None) -> None:
    assert resolve_tool(name, offered) == expected


def test_serve_provider_answers_over_a_socket() -> None:
    mock = _mock()
    mock.load(MockScript(turns=(MockTurn(text="hi"),)))
    with serve_provider(mock) as url:
        path, body, headers = _openai()
        reply = httpx2.post(url + path, json=body, headers=headers)
    assert reply.status_code == 200
    assert reply.json()["choices"][0]["message"]["content"] == "hi"


def test_a_turn_can_hold_its_answer_back() -> None:
    mock = _mock()
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    async def go() -> list[int]:
        mock.load(
            MockScript.model_validate(
                {"turns": [{"text": "wait", "delay_seconds": 2.5}, {"text": "now"}]}
            )
        )
        replies = []
        async with _client(provider_app(mock, sleep=sleep), "https://mock") as provider:
            for path, body, headers in (_anthropic(), _openai()):
                replies.append((await provider.post(path, json=body, headers=headers)).status_code)
        return replies

    assert asyncio.run(go()) == [200, 200]
    assert slept == [2.5]
