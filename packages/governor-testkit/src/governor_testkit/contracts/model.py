"""The ``ModelClient`` contract.

An adapter's test module provides three clients:

- ``text_client`` answers :data:`TEXT_REQUEST` with text (at least three
  times, two of them concurrently);
- ``tool_client`` answers :data:`TOOL_REQUEST` by calling the offered tool;
- ``failing_client`` fails its next call (for a real adapter: the endpoint
  returns an error), which must surface as ``ModelError``.

For a gateway adapter these point at a fake endpoint that returns canned
vendor responses; the contract checks the translation into canonical types.
"""

from __future__ import annotations

import asyncio

import pytest

from governor_core.ports.model import (
    ModelClient,
    ModelError,
    ModelRequest,
    ModelResponse,
    StopReason,
)
from governor_core.types.cost import Cost
from governor_core.types.messages import Message, Role, Section, Source
from governor_core.types.tools import ToolSpec
from governor_testkit.contracts._support import run

__all__ = ["CONTRACT_TOOL", "TEXT_REQUEST", "TOOL_REQUEST", "ModelClientContract"]

CONTRACT_TOOL = ToolSpec(
    name="contract/echo",
    description="Echo the text.",
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)


def _ask(text: str) -> Message:
    return Message(role=Role.USER, content=(Section(text=text, source=Source.INSTRUCTION),))


TEXT_REQUEST = ModelRequest(
    model="contract-model",
    system=(Section(text="You are a contract test.", source=Source.INSTRUCTION),),
    messages=(_ask("Say hello."),),
    max_tokens=64,
)

TOOL_REQUEST = ModelRequest(
    model="contract-model",
    messages=(_ask("Call contract/echo with the text 'hello'."),),
    tools=(CONTRACT_TOOL,),
    max_tokens=64,
)


def _check_response(response: ModelResponse, request: ModelRequest) -> None:
    assert isinstance(response, ModelResponse)
    assert response.message.role is Role.ASSISTANT
    assert response.model
    assert response.cost.usd >= 0
    assert isinstance(response.cost, Cost)
    calls = response.message.tool_calls
    assert len({c.id for c in calls}) == len(calls), "tool call ids must be unique"
    offered = {spec.name for spec in request.tools}
    assert {c.name for c in calls} <= offered, "a response names only offered tools, qualified"


class ModelClientContract:
    @pytest.fixture
    def text_client(self) -> ModelClient:
        raise NotImplementedError("override text_client")

    @pytest.fixture
    def tool_client(self) -> ModelClient:
        raise NotImplementedError("override tool_client")

    @pytest.fixture
    def failing_client(self) -> ModelClient:
        raise NotImplementedError("override failing_client")

    def test_satisfies_the_protocol(self, text_client: ModelClient) -> None:
        assert isinstance(text_client, ModelClient)

    def test_text_completion(self, text_client: ModelClient) -> None:
        response = run(text_client.complete(TEXT_REQUEST))
        _check_response(response, TEXT_REQUEST)
        assert not response.message.tool_calls
        assert response.stop_reason is not StopReason.TOOL_USE

    def test_tool_completion_uses_qualified_names(self, tool_client: ModelClient) -> None:
        response = run(tool_client.complete(TOOL_REQUEST))
        _check_response(response, TOOL_REQUEST)
        assert [c.name for c in response.message.tool_calls] == [CONTRACT_TOOL.name]
        assert response.stop_reason is StopReason.TOOL_USE

    def test_concurrent_calls(self, text_client: ModelClient) -> None:
        async def both() -> list[ModelResponse]:
            return list(
                await asyncio.gather(
                    text_client.complete(TEXT_REQUEST), text_client.complete(TEXT_REQUEST)
                )
            )

        for response in run(both()):
            _check_response(response, TEXT_REQUEST)

    def test_failure_is_a_model_error(self, failing_client: ModelClient) -> None:
        with pytest.raises(ModelError):
            run(failing_client.complete(TEXT_REQUEST))
