"""The compose stack's mock provider, driven by the real ``llm-anthropic`` adapter's wire format."""

from __future__ import annotations

import asyncio
import json

import httpx2

from governor_testkit.mock_anthropic import MockLlm, control_app, messages_app

KEY = "mock-key"
TOOLS: list[dict[str, object]] = [{"name": "notes__add_note", "input_schema": {"type": "object"}}]


def _client(app: object, base: str) -> httpx2.AsyncClient:
    transport = httpx2.ASGITransport(app=app)  # type: ignore[arg-type]  # a Starlette app
    return httpx2.AsyncClient(transport=transport, base_url=base)


type Call = tuple[dict[str, object], dict[str, str]]


def _scenario(mock: MockLlm, script: object, *requests: Call) -> list[httpx2.Response]:
    async def go() -> list[httpx2.Response]:
        async with _client(control_app(mock), "http://control") as control:
            loaded = await control.put("/_mock/script", content=json.dumps(script))
            assert loaded.status_code == 200, loaded.text
        replies = []
        async with _client(messages_app(mock), "https://mock") as provider:
            for body, headers in requests:
                replies.append(await provider.post("/v1/messages", json=body, headers=headers))
        return replies

    return asyncio.run(go())


SCRIPT = {
    "turns": [
        {"text": "noting", "calls": [{"name": "notes/add_note", "arguments": {"fact": 0}}]},
        {"calls": [{"name": "signal_transition", "arguments": {"trigger": "success"}}]},
    ]
}


def _request(tools: list[dict[str, object]], key: str | None = KEY, **headers: str) -> Call:
    body: dict[str, object] = {
        "model": "claude-haiku-4-5",
        "max_tokens": 10,
        "messages": [],
        "tools": tools,
    }
    return body, ({"x-api-key": key} if key else {}) | headers


def test_turns_are_sent_in_order_under_the_offered_wire_names() -> None:
    mock = MockLlm(api_key=KEY)
    finish: list[dict[str, object]] = [
        *TOOLS,
        {"name": "signal_transition", "input_schema": {"type": "object"}},
    ]
    first, second = _scenario(mock, SCRIPT, _request(finish), _request(finish))
    body = first.json()
    assert first.status_code == 200
    assert body["stop_reason"] == "tool_use"
    assert body["content"][0] == {"type": "text", "text": "noting"}
    assert body["content"][1]["name"] == "notes__add_note"
    assert body["content"][1]["input"] == {"fact": 0}
    assert second.json()["content"][0]["name"] == "signal_transition"
    state = mock.state()
    assert state.remaining == 0
    assert [c.had_api_key for c in state.calls] == [True, True]


def test_a_call_without_the_provider_key_is_refused() -> None:
    mock = MockLlm(api_key=KEY)
    [reply] = _scenario(mock, SCRIPT, _request(TOOLS, key=None))
    assert reply.status_code == 401
    assert mock.state().remaining == 2
    assert mock.state().calls[0].had_api_key is False


def test_a_bearer_token_must_not_reach_the_provider() -> None:
    mock = MockLlm(api_key=KEY)
    [reply] = _scenario(mock, SCRIPT, _request(TOOLS, authorization="Bearer phase-token"))
    assert reply.status_code == 400
    assert mock.state().calls[0].had_bearer is True


def test_a_tool_the_request_did_not_offer_and_an_exhausted_script_are_refused() -> None:
    mock = MockLlm(api_key=KEY)
    first, second, third = _scenario(
        mock, SCRIPT, _request(TOOLS), _request(TOOLS), _request(TOOLS)
    )
    assert first.status_code == 200
    assert second.status_code == 400  # signal_transition was not offered
    assert "signal_transition" in second.json()["error"]["message"]
    assert mock.state().remaining == 1
    assert third.status_code == 400


def test_a_turn_can_hold_its_answer_back() -> None:
    mock = MockLlm(api_key=KEY)
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    async def go() -> list[int]:
        async with _client(control_app(mock), "http://control") as control:
            script = {"turns": [{"text": "wait", "delay_seconds": 2.5}, {"text": "now"}]}
            assert (await control.put("/_mock/script", content=json.dumps(script))).is_success
        body, headers = _request([])
        async with _client(messages_app(mock, sleep=sleep), "https://mock") as provider:
            first = await provider.post("/v1/messages", json=body, headers=headers)
            second = await provider.post("/v1/messages", json=body, headers=headers)
        return [first.status_code, second.status_code]

    assert asyncio.run(go()) == [200, 200]
    assert slept == [2.5]
