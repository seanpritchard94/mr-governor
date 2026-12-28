"""The Chat Completions translation: request shape, names, usage, cost and errors."""

import asyncio
import json
from decimal import Decimal
from typing import Any

import httpx2
import pytest

from governor_core.model_bridge import ModelCallError
from governor_core.model_catalog import (
    ModelCapabilities,
    ModelCatalog,
    ModelEntry,
    ModelPrice,
    Thinking,
)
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
from governor_llm_openai.client import TOOL_ERROR_PREFIX, OpenAIChatClient

MODEL = "vendor/model-a"
STATS = ToolSpec(name="ds-tools/get_stats", input_schema={"type": "object"})

CATALOG = ModelCatalog(
    as_of="test",
    source="test",
    models=(
        ModelEntry(
            id=MODEL,
            provider="openrouter",
            price=ModelPrice(
                input=Decimal("0.10"),
                output=Decimal("0.50"),
                cache_write=Decimal("0.125"),
                cache_read=Decimal("0.01"),
            ),
            capabilities=ModelCapabilities(prompt_caching=True, thinking=Thinking.DISABLED),
        ),
        ModelEntry(
            id="vendor/plain",
            provider="openrouter",
            price=ModelPrice(input=Decimal(1), output=Decimal(2)),
        ),
    ),
)


class _Endpoint:
    def __init__(self, reply: object, status: int = 200) -> None:
        self.reply = reply
        self.status = status
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if isinstance(self.reply, bytes):
            return httpx2.Response(self.status, content=self.reply)
        return httpx2.Response(self.status, json=self.reply)

    # Any: the sent body is JSON the test indexes freely.
    def body(self) -> Any:
        return json.loads(self.requests[-1].content)


def _reply(
    content: str | None = "ok",
    *,
    tool_calls: list[dict[str, object]] | None = None,
    finish: str = "stop",
    usage: dict[str, object] | None = None,
) -> dict[str, object]:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _call(id_: str, name: str, arguments: str) -> dict[str, object]:
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": arguments}}


def _complete(endpoint: _Endpoint, request: ModelRequest) -> ModelResponse:
    client = OpenAIChatClient(
        "https://gateway.invalid/",
        httpx2.AsyncClient(transport=httpx2.MockTransport(endpoint)),
        catalog=CATALOG,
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


def test_request_shape_with_no_key_and_no_cache_markers() -> None:
    endpoint = _Endpoint(_reply())
    _complete(endpoint, _request())
    sent = endpoint.requests[-1]
    assert str(sent.url) == "https://gateway.invalid/v1/chat/completions"
    assert "authorization" not in sent.headers and "x-api-key" not in sent.headers
    assert endpoint.body() == {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": 'Frame.\n\n<data source="readme">\nReadme text.\n</data>',
            },
            {"role": "user", "content": "Go."},
        ],
        "max_completion_tokens": 100,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "ds-tools__get_stats",
                    "description": "",
                    "parameters": {"type": "object"},
                },
            }
        ],
        "reasoning_effort": "none",
    }


def test_no_tools_system_or_reasoning_field_when_there_are_none() -> None:
    endpoint = _Endpoint(_reply())
    _complete(endpoint, _request(model="vendor/plain", system=(), tools=()))
    assert set(endpoint.body()) == {"model", "messages", "max_completion_tokens"}


def test_tool_calls_and_results_round_trip_with_qualified_names() -> None:
    endpoint = _Endpoint(
        _reply(
            None,
            tool_calls=[_call("call_9", "ds-tools__get_stats", '{"col": "a"}')],
            finish="tool_calls",
        )
    )
    history = (
        Message(role=Role.USER, content=(Section(text="Go.", source=Source.INSTRUCTION),)),
        Message(
            role=Role.ASSISTANT,
            content=(
                Section(text="Looking.", source=Source.MODEL),
                ToolUseBlock(call=ToolCall(id="call_1", name=STATS.name, arguments={"x": 1})),
                ToolUseBlock(call=ToolCall(id="call_2", name=STATS.name)),
            ),
        ),
        Message(
            role=Role.USER,
            content=(
                ToolResultBlock(
                    call_id="call_1", result=ToolResult(structured_content={"rows": 3})
                ),
                ToolResultBlock(call_id="call_2", result=ToolResult(text="boom", is_error=True)),
                Section(text="A reminder.", source=Source.GATE),
            ),
        ),
    )
    response = _complete(endpoint, _request(messages=history))
    sent = endpoint.body()["messages"]
    assert sent[2] == {
        "role": "assistant",
        "content": '<data source="model">\nLooking.\n</data>',
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "ds-tools__get_stats", "arguments": '{"x": 1}'},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "ds-tools__get_stats", "arguments": "{}"},
            },
        ],
    }
    assert sent[3:] == [
        {"role": "tool", "tool_call_id": "call_1", "content": '{"rows": 3}'},
        {"role": "tool", "tool_call_id": "call_2", "content": f"{TOOL_ERROR_PREFIX}boom"},
        {"role": "user", "content": "A reminder."},
    ]
    calls = response.message.tool_calls
    assert [(c.id, c.name, c.arguments) for c in calls] == [("call_9", STATS.name, {"col": "a"})]
    assert response.stop_reason is StopReason.TOOL_USE


def test_an_assistant_turn_with_only_calls_sends_null_content() -> None:
    endpoint = _Endpoint(_reply())
    history = (
        Message(role=Role.USER, content=(Section(text="Go.", source=Source.INSTRUCTION),)),
        Message(role=Role.ASSISTANT, content=(ToolUseBlock(call=ToolCall(id="c", name="a/b")),)),
        Message(role=Role.USER, content=(ToolResultBlock(call_id="c", result=ToolResult()),)),
    )
    _complete(endpoint, _request(messages=history))
    sent = endpoint.body()["messages"]
    assert "content" not in sent[2]  # null is left out
    assert sent[3:] == [{"role": "tool", "tool_call_id": "c", "content": ""}]


def test_a_tool_call_reported_as_stop_is_still_tool_use() -> None:
    endpoint = _Endpoint(_reply(tool_calls=[_call("c", "ds-tools__get_stats", "")]))
    response = _complete(endpoint, _request())
    assert response.stop_reason is StopReason.TOOL_USE
    assert response.message.tool_calls[0].arguments == {}
    assert response.message.content[0] == Section(text="ok", source=Source.MODEL)


@pytest.mark.parametrize(
    ("finish", "stop"),
    [
        ("stop", StopReason.END_TURN),
        ("length", StopReason.MAX_TOKENS),
        ("content_filter", StopReason.REFUSAL),
        ("error", StopReason.OTHER),
    ],
)
def test_finish_reasons(finish: str, stop: StopReason) -> None:
    response = _complete(_Endpoint(_reply(finish=finish)), _request())
    assert response.stop_reason is stop


def test_a_refusal_is_text_and_a_refusal_stop() -> None:
    reply = _reply(None)
    reply["choices"][0]["message"]["refusal"] = "I can't."  # type: ignore[index]  # test JSON
    response = _complete(_Endpoint(reply), _request())
    assert response.stop_reason is StopReason.REFUSAL
    assert response.message.content[0].text == "I can't."  # type: ignore[union-attr]  # a Section


def test_an_empty_reply_is_an_empty_text_turn() -> None:
    response = _complete(_Endpoint(_reply(None)), _request())
    assert response.message.content == (Section(text="", source=Source.MODEL),)


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]", '"text"'])
def test_unreadable_arguments_are_a_model_error_not_a_guess(arguments: str) -> None:
    endpoint = _Endpoint(_reply(tool_calls=[_call("c", "ds-tools__get_stats", arguments)]))
    with pytest.raises(ModelCallError, match="arguments"):
        _complete(endpoint, _request())


def test_an_unoffered_name_comes_back_as_written() -> None:
    endpoint = _Endpoint(_reply(tool_calls=[_call("c", "made_up", "{}")], finish="tool_calls"))
    assert _complete(endpoint, _request()).message.tool_calls[0].name == "made_up"


def test_a_long_name_fits_openais_64_characters() -> None:
    long = ToolSpec(name="target/" + "t" * 100)
    endpoint = _Endpoint(_reply())
    _complete(endpoint, _request(tools=(long,)))
    wire = endpoint.body()["tools"][0]["function"]["name"]
    assert len(wire) <= 64
    endpoint.reply = _reply(tool_calls=[_call("c", wire, "{}")], finish="tool_calls")
    assert _complete(endpoint, _request(tools=(long,))).message.tool_calls[0].name == long.name


def test_usage_buckets_are_disjoint_and_priced_from_the_catalog() -> None:
    usage = {
        "prompt_tokens": 4_000_000,
        "completion_tokens": 1_000_000,
        "prompt_tokens_details": {"cached_tokens": 1_000_000, "cache_write_tokens": 1_000_000},
    }
    response = _complete(_Endpoint(_reply(usage=usage)), _request())
    assert response.usage.input_tokens == 2_000_000
    assert response.usage.cache_read_tokens == 1_000_000
    assert response.usage.cache_write_tokens == 1_000_000
    assert response.usage.output_tokens == 1_000_000
    # 2M input at $0.10, 1M cache reads at $0.01, 1M writes at $0.125, 1M output at $0.50.
    assert response.cost.usd == Decimal("0.2") + Decimal("0.01") + Decimal("0.125") + Decimal("0.5")


def test_an_unpriced_model_is_refused_before_any_call() -> None:
    endpoint = _Endpoint(_reply())
    with pytest.raises(ModelError, match="not in the model catalog"):
        _complete(endpoint, _request(model="gpt-unknown"))
    assert endpoint.requests == []


@pytest.mark.parametrize("status", [400, 401, 429, 500, 502])
def test_an_error_reply_is_a_model_error_and_is_not_retried(status: int) -> None:
    endpoint = _Endpoint({"error": {"message": "nope", "code": status}}, status=status)
    with pytest.raises(ModelCallError, match=f"HTTP {status}: nope") as caught:
        _complete(endpoint, _request())
    assert caught.value.status == status
    assert len(endpoint.requests) == 1


def test_a_non_json_error_body_is_quoted() -> None:
    endpoint = _Endpoint(b"failed to process LLM response", status=502)
    with pytest.raises(ModelCallError, match="failed to process LLM response"):
        _complete(endpoint, _request())


@pytest.mark.parametrize("body", [b"{}", b'{"model": "m", "choices": []}', b"not json"])
def test_an_unreadable_reply_is_a_model_error(body: bytes) -> None:
    with pytest.raises(ModelCallError, match="could not be read"):
        _complete(_Endpoint(body), _request())


def test_a_transport_failure_is_a_model_error() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    client = OpenAIChatClient(
        "https://gateway.invalid",
        httpx2.AsyncClient(transport=httpx2.MockTransport(refuse)),
        catalog=CATALOG,
    )
    with pytest.raises(ModelCallError, match="refused"):
        asyncio.run(client.complete(_request()))


@pytest.mark.parametrize(
    ("status", "refused"),
    [(400, True), (401, True), (403, True), (429, False), (408, False), (500, False), (503, False)],
)
def test_a_4xx_reply_but_408_is_a_refused_request(status: int, refused: bool) -> None:
    # A refused request says nothing about the listener's health, so the
    # worker's circuit breaker does not count it (plan 3.5).
    endpoint = _Endpoint({"error": {"message": "nope"}}, status=status)
    with pytest.raises(ModelError) as raised:
        _complete(endpoint, _request())
    assert isinstance(raised.value, ModelRequestRefused) is refused


def test_an_unpriced_model_is_a_refused_request_and_a_transport_failure_is_not() -> None:
    with pytest.raises(ModelRequestRefused):
        _complete(_Endpoint(_reply()), _request(model="gpt-unknown"))

    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    client = OpenAIChatClient(
        "https://gateway.invalid",
        httpx2.AsyncClient(transport=httpx2.MockTransport(refuse)),
        catalog=CATALOG,
    )
    with pytest.raises(ModelError) as raised:
        asyncio.run(client.complete(_request()))
    assert not isinstance(raised.value, ModelRequestRefused)
