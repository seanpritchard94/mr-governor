"""Plan 7.1, live: one phase visit on Haiku 5.5 through Pydantic AI and the gateway's LLM listener.

Skipped unless ``MRG_LIVE_GATEWAY`` names an LLM listener that routes
``claude-*`` to Anthropic, such as ``gateway.yaml`` here (README.md). The
test process holds no provider key: the gateway does.
"""

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from pydantic import HttpUrl, SecretStr

from governor_core.engine.prompting import finish_tool_spec
from governor_core.events import EventBus, ToolCalled
from governor_core.gates import generic_gates
from governor_core.hooks import PhaseHooks
from governor_core.lifecycle.schema import Budgets
from governor_core.ports.runtime import PhaseSpec
from governor_core.ports.tools import StubToolSession, ToolSession
from governor_core.types.messages import Section, Source
from governor_core.types.tools import ToolResult, ToolSpec
from governor_runtime_pydantic_ai import AnthropicGateway, PydanticAIRuntime

GATEWAY = os.environ.get("MRG_LIVE_GATEWAY")
pytestmark = pytest.mark.skipif(not GATEWAY, reason="set MRG_LIVE_GATEWAY to run the live check")

NOTE = ToolSpec(
    name="notes/add_note",
    description="Save a short note.",
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)
TRIGGERS = ("success", "data_issue")


def test_a_visit_saves_a_note_and_finishes() -> None:
    assert GATEWAY is not None
    session = StubToolSession({NOTE.name: ToolResult(text="saved note 1")}, specs=[NOTE])
    bus = EventBus()
    events: list[ToolCalled] = []
    bus.subscribe(ToolCalled, events.append)

    @asynccontextmanager
    async def open_session(spec: PhaseSpec) -> AsyncIterator[ToolSession]:
        yield session

    runtime = PydanticAIRuntime(
        AnthropicGateway(GATEWAY, max_tokens=300, timeout_seconds=60.0), open_session, bus
    )
    spec = PhaseSpec(
        run_id="live-7-1",
        phase="Notes",
        visit=0,
        system=(
            Section(
                text=(
                    "You keep notes. Save one note that says 'pydantic ai works' with the "
                    "notes tool, then call signal_transition with trigger 'success'. Be brief."
                ),
                source=Source.INSTRUCTION,
            ),
        ),
        mcp_url=HttpUrl("https://gateway.invalid/runs/live-7-1/mcp"),
        token=SecretStr("live-check-token"),
        model_tier="standard",
        model="claude-haiku-5-5",
        budgets=Budgets(turns=6, cost_usd=0.05),
        triggers=TRIGGERS,
        finish_tool=finish_tool_spec(TRIGGERS),
    )
    outcome = asyncio.run(runtime.run_phase(spec, PhaseHooks(generic_gates("data_issue"))))
    print(f"outcome: {outcome.model_dump_json()}")  # noqa: T201
    assert outcome.trigger == "success"
    assert [c.name for c in session.calls] == [NOTE.name]
    assert "pydantic ai works" in str(session.calls[0].arguments.get("text", "")).lower()
    assert [e.tool for e in events] == [NOTE.name]
    assert outcome.cost.usd > 0
    assert 2 <= outcome.stats.turns <= 6
