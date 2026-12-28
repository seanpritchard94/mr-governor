"""The Messages translation: request shape, names, caching, cost and errors."""

import asyncio
import json
from decimal import Decimal
from typing import Any

import httpx2
import pytest

from governor_core.model_catalog import ModelCatalog, ModelEntry, ModelPrice
from governor_core.ports.model import (
    ModelError,
    ModelRequest,
    ModelRequestRefused,
    ModelResponse,
    StopReason,
)
from governor_core.types.messages import (
    Message,
    Role,
    Section,
    Source,
    ToolResultBlock,
    ToolUseBlock,
)
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec
from governor_llm_anthropic.client import ANTHROPIC_VERSION, AnthropicMessagesClient, ToolNames

MODEL = "claude-sonnet-5-5"
STATS = ToolSpec(name="ds-tools/get_stats", input_schema={"type": "object"})


class _Endpoint:
    def __init__(self, reply: dict[str, object], status: int = 200) -> None:
        self.reply = reply
        self.status = status
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return httpx2.Response(self.status, json=self.reply)

    # Any: the sent body is JSON the test indexes freely.
    def body(self) -> Any:
        return json.loads(self.requests[-1].content)


def _reply(*content: dict[str, object], stop: str = "end_turn", **usage: int) -> dict[str, object]:
    return {
        "id": "msg",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": list(content) or [{"type": "text", "text": "ok"}],
        "stop_reason": stop,
        "usage": {"input_tokens": 0, "output_tokens": 0, **usage},
    }


def _complete(
    endpoint: _Endpoint, request: ModelRequest, catalog: ModelCatalog | None = None
) -> ModelResponse:
    client = AnthropicMessagesClient(
        "https://gateway.invalid/",
        httpx2.AsyncClient(transport=httpx2.MockTransport(endpoint)),
        catalog=catalog,
    )
    return asyncio.run(client.complete(request))


def _request(**changes: object) -> ModelRequest:
    fields: dict[str, object] = {
        "model": MODEL,
        "system": (
            Section(text="Frame.", source=Source.INSTRUCTION),
            Section(text="Readme text.", source=Source.README),
        ),
        "messages": (
            Message(role=Role.USER, content=(Section(text="Go.", source=Source.INSTRUCTION),)),
        ),
        "tools": (STATS,),
        "max_tokens": 100,
    }
    fields.update(changes)
    return ModelRequest.model_validate(fields)


def test_request_shape_with_cache_markers_and_no_key() -> None:
    endpoint = _Endpoint(_reply())
    _complete(endpoint, _request())
    sent = endpoint.requests[-1]
    assert str(sent.url) == "https://gateway.invalid/v1/messages"
    assert sent.headers["anthropic-version"] == ANTHROPIC_VERSION
    assert "x-api-key" not in sent.headers and "authorization" not in sent.headers
    body = endpoint.body()
    assert body["system"] == [
        {"type": "text", "text": "Frame."},
        {
            "type": "text",
            "text": '<data source="readme">\nReadme text.\n</data>',
            "cache_control": {"type": "ephemeral"},
        },
    ]
    assert body["tools"] == [
        {
            "name": "ds-tools__get_stats",
            "description": "",
            "input_schema": {"type": "object"},
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert body["thinking"] == {"type": "between_tools"}
    assert body["max_tokens"] == 100


def test_no_cache_markers_when_caching_is_off() -> None:
    endpoint = _Endpoint(_reply())
    _complete(endpoint, _request(prompt_cache=False))
    body = endpoint.body()
    assert all("cache_control" not in block for block in body["system"])
    assert all("cache_control" not in tool for tool in body["tools"])


def test_tool_calls_and_results_round_trip_with_qualified_names() -> None:
    endpoint = _Endpoint(
        _reply(
            {
                "type": "tool_use",
                "id": "toolu_9",
                "name": "ds-tools__get_stats",
                "input": {"col": "a"},
            },
            stop="tool_use",
        )
    )
    history = (
        Message(role=Role.USER, content=(Section(text="Go.", source=Source.INSTRUCTION),)),
        Message(
            role=Role.ASSISTANT,
            content=(ToolUseBlock(call=ToolCall(id="toolu_1", name=STATS.name)),),
        ),
        Message(
            role=Role.USER,
            content=(
                ToolResultBlock(
                    call_id="toolu_1", result=ToolResult(structured_content={"rows": 3})
                ),
                ToolResultBlock(call_id="toolu_2", result=ToolResult(text="boom", is_error=True)),
            ),
        ),
    )
    response = _complete(endpoint, _request(messages=history))
    sent = endpoint.body()["messages"]
    assert sent[1]["content"][0] == {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "ds-tools__get_stats",
        "input": {},
    }
    assert sent[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"rows": 3}'},
        {"type": "tool_result", "tool_use_id": "toolu_2", "content": "boom", "is_error": True},
    ]
    calls = response.message.tool_calls
    assert [(c.id, c.name, c.arguments) for c in calls] == [("toolu_9", STATS.name, {"col": "a"})]
    assert response.stop_reason is StopReason.TOOL_USE


def test_an_unoffered_name_comes_back_as_written() -> None:
    endpoint = _Endpoint(
        _reply({"type": "tool_use", "id": "t", "name": "made_up", "input": {}}, stop="tool_use")
    )
    response = _complete(endpoint, _request())
    assert response.message.tool_calls[0].name == "made_up"


def test_names_that_collide_or_are_long_stay_distinct() -> None:
    names = ToolNames(["a.b/c", "a-b/c", "a_b/c", "x/" + "t" * 140])
    wires = [names.to_wire(n) for n in ("a.b/c", "a-b/c", "x/" + "t" * 140)]
    assert len(set(wires)) == 3
    assert all(len(w) <= 128 for w in wires)
    assert names.from_wire(names.to_wire("a.b/c")) == "a.b/c"


def test_cost_is_metered_from_the_catalog() -> None:
    endpoint = _Endpoint(
        _reply(
            input_tokens=1_000_000,
            output_tokens=1_000_000,
            cache_creation_input_tokens=1_000_000,
            cache_read_input_tokens=1_000_000,
        )
    )
    response = _complete(endpoint, _request())
    # $2 input, $10 output, writes at 1.25x, reads at 0.05x of the input rate.
    assert response.cost.usd == Decimal("2") + Decimal("10") + Decimal("2.5") + Decimal("0.1")
    assert response.usage.cache_read_tokens == 1_000_000


@pytest.mark.parametrize(
    ("model", "thinking"),
    [
        ("claude-haiku-5-5", {"type": "disabled"}),
        ("claude-sonnet-5-5", {"type": "between_tools"}),
        ("claude-sonnet-5-6", None),
        ("claude-opus-5-6", None),
        ("claude-haiku-4-5", None),
    ],
)
def test_thinking_follows_the_catalog(model: str, thinking: dict[str, str] | None) -> None:
    endpoint = _Endpoint(_reply())
    _complete(endpoint, _request(model=model))
    assert endpoint.body().get("thinking") == thinking


def test_a_model_without_prompt_caching_gets_no_cache_markers() -> None:
    catalog = ModelCatalog(
        as_of="test",
        source="test",
        models=(
            ModelEntry(
                id="plain-model",
                provider="test",
                price=ModelPrice(input=Decimal(1), output=Decimal(2)),
            ),
        ),
    )
    endpoint = _Endpoint(_reply(input_tokens=1_000_000, output_tokens=1_000_000))
    response = _complete(endpoint, _request(model="plain-model"), catalog)
    body = endpoint.body()
    assert all("cache_control" not in block for block in body["system"])
    assert all("cache_control" not in tool for tool in body["tools"])
    assert "thinking" not in body
    assert response.cost.usd == Decimal(3)
    # The deployment's catalog replaces the default: a default model is now unpriced.
    with pytest.raises(ModelError, match="not in the model catalog"):
        _complete(endpoint, _request(), catalog)


def test_an_unpriced_model_is_refused_before_any_call() -> None:
    endpoint = _Endpoint(_reply())
    with pytest.raises(ModelError, match="chat model 'jev-1.16.0' is not in the model catalog"):
        _complete(endpoint, _request(model="jev-1.16.0"))
    with pytest.raises(ModelError, match="not in the model catalog"):
        _complete(endpoint, _request(model="gpt-unknown"))
    assert endpoint.requests == []


@pytest.mark.parametrize("status", [400, 429, 500, 529])
def test_an_error_reply_is_a_model_error_and_is_not_retried(status: int) -> None:
    endpoint = _Endpoint(
        {"type": "error", "error": {"type": "x", "message": "nope"}}, status=status
    )
    with pytest.raises(ModelError, match="nope"):
        _complete(endpoint, _request())
    assert len(endpoint.requests) == 1


@pytest.mark.parametrize(
    ("status", "refused"),
    [(400, True), (401, True), (429, True), (408, False), (500, False), (529, False)],
)
def test_a_4xx_reply_but_408_is_a_refused_request(status: int, refused: bool) -> None:
    # A refused request says nothing about the listener's health, so the
    # worker's circuit breaker does not count it (plan 3.5).
    endpoint = _Endpoint(
        {"type": "error", "error": {"type": "x", "message": "nope"}}, status=status
    )
    with pytest.raises(ModelError) as raised:
        _complete(endpoint, _request())
    assert isinstance(raised.value, ModelRequestRefused) is refused


def test_an_unpriced_model_is_a_refused_request() -> None:
    with pytest.raises(ModelRequestRefused):
        _complete(_Endpoint(_reply()), _request(model="gpt-unknown"))


def test_an_unreadable_reply_is_a_model_error() -> None:
    endpoint = _Endpoint({"unexpected": True})
    with pytest.raises(ModelError, match="could not be read"):
        _complete(endpoint, _request())


def test_a_reply_with_only_thinking_is_an_empty_text_turn() -> None:
    endpoint = _Endpoint(_reply({"type": "thinking", "thinking": "hmm", "signature": "s"}))
    response = _complete(endpoint, _request())
    assert response.message.content == (Section(text="", source=Source.MODEL),)


def test_empty_text_is_never_sent() -> None:
    endpoint = _Endpoint(_reply())
    history = (
        Message(role=Role.USER, content=(Section(text="Go.", source=Source.INSTRUCTION),)),
        Message(role=Role.ASSISTANT, content=(Section(text="", source=Source.MODEL),)),
        Message(
            role=Role.USER,
            content=(
                Section(text="", source=Source.GATE),
                Section(text="Please call a tool.", source=Source.GATE),
            ),
        ),
    )
    _complete(endpoint, _request(messages=history))
    sent = endpoint.body()["messages"]
    assert sent[1]["content"] == [{"type": "text", "text": "(no content)"}]
    assert sent[2]["content"] == [{"type": "text", "text": "Please call a tool."}]
