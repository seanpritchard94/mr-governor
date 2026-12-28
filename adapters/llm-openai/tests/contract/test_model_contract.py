"""``OpenAIChatClient`` against the ``ModelClient`` contract.

The endpoint is an ``httpx2.MockTransport`` that answers like Chat Completions
(through the gateway's LLM listener), so the contract checks the translation
into canonical types with no network and no key.
"""

import json
from decimal import Decimal

import httpx2
import pytest

from governor_core.model_catalog import ModelCatalog, ModelEntry, ModelPrice
from governor_core.ports.model import ModelClient
from governor_llm_openai.client import OpenAIChatClient
from governor_testkit.contracts.model import ModelClientContract

MODEL = "contract-model"
CATALOG = ModelCatalog(
    as_of="test",
    source="test",
    models=(
        ModelEntry(
            id=MODEL, provider="test", price=ModelPrice(input=Decimal(1), output=Decimal(5))
        ),
    ),
)


def _completion(message: dict[str, object], finish: str) -> dict[str, object]:
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }


def _text_reply(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json=_completion({"role": "assistant", "content": "hello"}, "stop"))


def _tool_reply(request: httpx2.Request) -> httpx2.Response:
    name = json.loads(request.content)["tools"][0]["function"]["name"]
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": '{"text": "hello"}'},
    }
    return httpx2.Response(
        200,
        json=_completion(
            {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
        ),
    )


def _failing(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(503, json={"error": {"message": "unavailable", "code": 503}})


def _client(handler: object) -> OpenAIChatClient:
    transport = httpx2.MockTransport(handler)  # type: ignore[arg-type]  # a request handler
    return OpenAIChatClient(
        "https://gateway.invalid", httpx2.AsyncClient(transport=transport), catalog=CATALOG
    )


class TestOpenAIChatClient(ModelClientContract):
    @pytest.fixture
    def text_client(self) -> ModelClient:
        return _client(_text_reply)

    @pytest.fixture
    def tool_client(self) -> ModelClient:
        return _client(_tool_reply)

    @pytest.fixture
    def failing_client(self) -> ModelClient:
        return _client(_failing)
