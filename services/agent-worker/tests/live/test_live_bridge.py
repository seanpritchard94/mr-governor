"""Plan 3.1, live: the same request on two providers differs only in configuration.

Skipped unless ``MRG_LIVE_GATEWAY`` names an LLM listener that routes
``claude-*`` to Anthropic and ``anthropic/*`` to OpenRouter, such as
``gateway.yaml`` here (README.md). The test process holds no provider key:
the gateway does. Each case is one or two Haiku 5.5 calls of a few hundred
tokens.
"""

import asyncio
import os
from pathlib import Path

import pytest

from governor_core.ports.model import MODEL_PORT, ModelClient, ModelRequest, StopReason
from governor_core.registry import Registry
from governor_core.types.json import JsonObject
from governor_core.types.messages import (
    Message,
    Role,
    Section,
    Source,
    ToolResultBlock,
    ToolUseBlock,
)
from governor_core.types.tools import ToolResult, ToolSpec

GATEWAY = os.environ.get("MRG_LIVE_GATEWAY")
pytestmark = pytest.mark.skipif(not GATEWAY, reason="set MRG_LIVE_GATEWAY to run the live check")

CATALOG = Path(__file__).with_name("catalog.yaml")
ECHO = ToolSpec(
    name="notes/add_note",
    description="Save a short note.",
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)
# The two configurations: (GOVERNOR_MODEL adapter, the model the tier binds).
PROVIDERS = [("anthropic", "claude-haiku-5-5"), ("openai", "anthropic/claude-haiku-5.5")]


def _client(adapter: str) -> ModelClient:
    assert GATEWAY is not None
    options: JsonObject = {
        "base_url": GATEWAY,
        "model_catalog": str(CATALOG),
        "timeout_seconds": 60.0,
    }
    return Registry(MODEL_PORT).create(adapter, options)


def _user(text: str) -> Message:
    return Message(role=Role.USER, content=(Section(text=text, source=Source.INSTRUCTION),))


@pytest.mark.parametrize(("adapter", "model"), PROVIDERS)
def test_a_tool_loop_runs_on_either_provider(adapter: str, model: str) -> None:
    # One event loop for both calls: the client's connection pool belongs to it.
    asyncio.run(_tool_loop(_client(adapter), adapter, model))


async def _tool_loop(client: ModelClient, adapter: str, model: str) -> None:
    system = (Section(text="You save notes when asked. Be brief.", source=Source.INSTRUCTION),)
    ask = _user("Save a note that says 'bridge works', then tell me you did.")
    first = await client.complete(
        ModelRequest(model=model, system=system, messages=(ask,), tools=(ECHO,), max_tokens=200)
    )
    assert first.stop_reason is StopReason.TOOL_USE
    (call,) = first.message.tool_calls
    assert call.name == ECHO.name
    assert "bridge works" in str(call.arguments.get("text", "")).lower()
    assert first.cost.usd > 0 and first.usage.output_tokens > 0

    result = Message(
        role=Role.USER,
        content=(ToolResultBlock(call_id=call.id, result=ToolResult(text="saved note 1")),),
    )
    second = await client.complete(
        ModelRequest(
            model=model,
            system=system,
            messages=(ask, first.message, result),
            tools=(ECHO,),
            max_tokens=200,
        )
    )
    assert second.stop_reason is StopReason.END_TURN
    assert not second.message.tool_calls
    assert any(isinstance(b, Section) and b.text for b in second.message.content)
    assert not any(isinstance(b, ToolUseBlock) for b in second.message.content)
    print(f"{adapter} {model}: {first.cost.usd + second.cost.usd} USD")  # noqa: T201
