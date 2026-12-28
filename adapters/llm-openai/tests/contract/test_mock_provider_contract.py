"""``OpenAIChatClient`` against the ``ModelClient`` contract, over HTTP to the testkit's mock provider.

The mock (plan 3.6) answers ``/v1/chat/completions`` from a script in its own
reading of the wire, so this checks the adapter's request shape against a
second implementation of it, not only its own canned replies. The test's
``httpx2`` client plays the gateway's part and attaches the provider key as a
bearer token; the adapter itself sends none.
"""

from collections.abc import Iterator
from decimal import Decimal

import httpx2
import pytest

from governor_core.model_catalog import ModelCatalog, ModelEntry, ModelPrice
from governor_core.ports.model import ModelClient
from governor_llm_openai.client import OpenAIChatClient
from governor_testkit.contracts.model import CONTRACT_TOOL, ModelClientContract
from governor_testkit.mock_llm import (
    MockCall,
    MockError,
    MockLlm,
    MockProtocol,
    MockScript,
    MockTurn,
    serve_provider,
)

KEY = "mock-openai-provider-key"
CATALOG = ModelCatalog(
    as_of="test",
    source="test",
    models=(
        ModelEntry(
            id="contract-model",
            provider="test",
            price=ModelPrice(input=Decimal(1), output=Decimal(5)),
        ),
    ),
)


def _served(*turns: MockTurn) -> Iterator[ModelClient]:
    mock = MockLlm(api_key="unused-anthropic-key", openai_api_key=KEY)
    mock.load(MockScript(turns=turns))
    with serve_provider(mock) as url:
        http = httpx2.AsyncClient(headers={"authorization": f"Bearer {KEY}"}, timeout=30)
        yield OpenAIChatClient(url, http, catalog=CATALOG)
    calls = mock.state().calls
    assert all(c.protocol is MockProtocol.OPENAI for c in calls)
    assert all(c.had_provider_key and not c.had_caller_token for c in calls)


class TestOpenAIChatAgainstTheMockProvider(ModelClientContract):
    @pytest.fixture
    def text_client(self) -> Iterator[ModelClient]:
        yield from _served(*(MockTurn(text="hello") for _ in range(3)))

    @pytest.fixture
    def tool_client(self) -> Iterator[ModelClient]:
        call = MockCall(name=CONTRACT_TOOL.name, arguments={"text": "hello"})
        yield from _served(MockTurn(calls=(call,)))

    @pytest.fixture
    def failing_client(self) -> Iterator[ModelClient]:
        yield from _served(MockTurn(error=MockError(status=503, kind="overloaded")))
