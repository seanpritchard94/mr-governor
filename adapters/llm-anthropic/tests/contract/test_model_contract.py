"""``AnthropicMessagesClient`` against the ``ModelClient`` contract.

The endpoint is an ``httpx2.MockTransport`` that answers like the Messages
API (through the gateway's LLM listener), so the contract checks the
translation into canonical types with no network and no key.
"""

import json

import httpx2
import pytest

from governor_core.ports.model import ModelClient
from governor_llm_anthropic.client import AnthropicMessagesClient
from governor_testkit.contracts.model import ModelClientContract

MODEL = "claude-haiku-4-5"


def _text_reply(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [{"type": "text", "text": "hello"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 2},
        },
    )


def _tool_reply(request: httpx2.Request) -> httpx2.Response:
    sent = json.loads(request.content)
    name = sent["tools"][0]["name"]
    return httpx2.Response(
        200,
        json={
            "id": "msg_2",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [
                {"type": "tool_use", "id": "toolu_1", "name": name, "input": {"text": "hello"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 20, "output_tokens": 5},
        },
    )


def _failing(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        529, json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    )


def _client(handler: object) -> AnthropicMessagesClient:
    transport = httpx2.MockTransport(handler)  # type: ignore[arg-type]  # a request handler
    return AnthropicMessagesClient(
        "https://gateway.invalid", httpx2.AsyncClient(transport=transport)
    )


class _Contract(ModelClientContract):
    """The contract's model id, mapped onto a catalog model by the fixtures below."""


@pytest.fixture(autouse=True)
def _contract_model_is_priced(monkeypatch: pytest.MonkeyPatch) -> None:
    # The contract's requests name "contract-model"; price it as a real catalog entry.
    from governor_llm_anthropic import catalog

    monkeypatch.setitem(catalog.MODELS, "contract-model", catalog.MODELS[MODEL])


class TestAnthropicMessagesClient(_Contract):
    @pytest.fixture
    def text_client(self) -> ModelClient:
        return _client(_text_reply)

    @pytest.fixture
    def tool_client(self) -> ModelClient:
        return _client(_tool_reply)

    @pytest.fixture
    def failing_client(self) -> ModelClient:
        return _client(_failing)
