"""The real model path: Pydantic AI's Anthropic model and SDK over HTTP, against the mock provider.

A transport stands in for the gateway's LLM listener: it records what the
worker sent, then does the gateway's part (drop the caller's token, attach
the provider key) before the mock provider answers (plan 3.6).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx2
import pytest
from opentelemetry import propagate, trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags
from pydantic import HttpUrl, SecretStr

from governor_core.engine.prompting import finish_tool_spec
from governor_core.events import EventBus
from governor_core.hooks import PhaseHooks
from governor_core.ports.runtime import PhaseSpec
from governor_core.ports.tools import StubToolSession, ToolSession
from governor_core.types.messages import Section, Source
from governor_runtime_pydantic_ai import (
    REPROMPT,
    AnthropicGateway,
    PydanticAIModelError,
    PydanticAIRuntime,
)
from governor_testkit.contracts.tools import stub_results
from governor_testkit.mock_llm import (
    MockError,
    MockLlm,
    MockScript,
    MockTurn,
    mock_turns,
    serve_provider,
)
from governor_testkit.scripted_llm import call, finish, say

MOCK_KEY = "mock-provider-key"
TRIGGERS = ("success", "data_issue")


def spec(**changes: Any) -> PhaseSpec:
    return PhaseSpec(
        run_id="run-1",
        phase="Modeling",
        visit=0,
        system=(
            Section(text="You are the modeler.", source=Source.INSTRUCTION),
            Section(text="Goal: fit a model.", source=Source.INSTRUCTION, key="goal"),
        ),
        mcp_url=HttpUrl("https://gateway.invalid/runs/run-1/mcp"),
        token=SecretStr("phase-token"),
        model_tier="standard",
        model="claude-haiku-5-5",
        triggers=TRIGGERS,
        finish_tool=finish_tool_spec(TRIGGERS),
        **changes,
    )


@dataclass
class Sent:
    path: str
    headers: dict[str, str]
    body: dict[str, Any]


@dataclass
class GatewayStandIn(httpx2.AsyncBaseTransport):
    """Records each request as the worker sent it, then swaps credentials as the gateway does."""

    inner: httpx2.AsyncBaseTransport = field(default_factory=httpx2.AsyncHTTPTransport)
    sent: list[Sent] = field(default_factory=list)

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        body = await request.aread()
        self.sent.append(
            Sent(
                path=request.url.raw_path.decode(),
                headers={k.lower(): v for k, v in request.headers.items()},
                body=json.loads(body),
            )
        )
        request.headers.pop("authorization", None)
        request.headers["x-api-key"] = MOCK_KEY
        return await self.inner.handle_async_request(request)


@contextmanager
def mock_provider(turns: tuple[MockTurn, ...]) -> Iterator[tuple[MockLlm, str]]:
    mock = MockLlm(api_key=MOCK_KEY)
    mock.load(MockScript(turns=turns))
    with serve_provider(mock) as url:
        yield mock, url


def runtime(url: str, gateway: GatewayStandIn) -> PydanticAIRuntime:
    @asynccontextmanager
    async def open_session(s: PhaseSpec) -> AsyncIterator[ToolSession]:
        yield StubToolSession(stub_results())

    models = AnthropicGateway(url, http_client=lambda: httpx2.AsyncClient(transport=gateway))
    return PydanticAIRuntime(models, open_session, EventBus())


def test_a_visit_runs_over_the_anthropic_wire(monkeypatch: pytest.MonkeyPatch) -> None:
    # A provider key in the worker's environment must never leave it.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "leaked-key")
    turns = mock_turns([call("contract/echo", {"text": "hi"}), finish("success")])
    gateway = GatewayStandIn()
    with mock_provider(turns) as (mock, url):
        outcome = asyncio.run(runtime(url, gateway).run_phase(spec(), PhaseHooks()))
    assert outcome.trigger == "success"
    assert outcome.stats.turns == 2
    # Two turns at the mock's 100 input and 20 output tokens, priced from the catalog.
    assert outcome.cost.usage.input_tokens == 200
    assert outcome.cost.usage.output_tokens == 40
    assert outcome.cost.usd > 0

    calls = mock.state().calls
    assert len(calls) == 2  # one HTTP call per model turn
    assert all(c.had_provider_key and not c.had_caller_token for c in calls)
    first = gateway.sent[0]
    assert first.path.startswith("/v1/messages")
    assert first.headers["authorization"] == "Bearer phase-token"
    assert "x-api-key" not in first.headers
    assert first.body["model"] == "claude-haiku-5-5"
    # The catalog's settings for Haiku 5.5: thinking off and cache markers.
    assert first.body["thinking"] == {"type": "disabled"}
    assert {t["name"] for t in first.body["tools"]} >= {"contract__echo", "signal_transition"}
    system = first.body["system"]
    text = system if isinstance(system, str) else "".join(b["text"] for b in system)
    assert text == "You are the modeler.\n\nGoal: fit a model."
    assert "cache_control" in json.dumps(first.body)


def test_a_provider_error_is_sent_once_and_fails_the_visit() -> None:
    turns = (MockTurn(error=MockError(status=529, kind="overloaded_error")),)
    gateway = GatewayStandIn()
    with mock_provider(turns) as (mock, url):
        with pytest.raises(PydanticAIModelError) as raised:
            asyncio.run(runtime(url, gateway).run_phase(spec(), PhaseHooks()))
    assert raised.value.status == 529
    assert len(mock.state().calls) == 1  # no SDK retry: retries belong to the gateway


def test_the_engine_span_context_reaches_the_llm_listener() -> None:
    trace_id = 0x0AF7651916CD43DD8448EB211C80319C
    parent = SpanContext(
        trace_id=trace_id, span_id=0xB7AD6B7169203331, is_remote=True, trace_flags=TraceFlags(1)
    )
    carrier: dict[str, str] = {}
    with trace.use_span(NonRecordingSpan(parent)):
        propagate.inject(carrier)
    turns = mock_turns([finish("success")])
    gateway = GatewayStandIn()
    with mock_provider(turns) as (_, url):
        asyncio.run(runtime(url, gateway).run_phase(spec(span_context=carrier), PhaseHooks()))
    traceparent = gateway.sent[0].headers["traceparent"]
    assert traceparent.split("-")[1] == f"{trace_id:032x}"


def test_the_model_may_answer_in_text_and_is_reprompted() -> None:
    # Record 0027: with a text output beside the finish tool, Pydantic AI lets
    # the model answer in prose (tool_choice auto, as the reference runtime
    # sends none), so SilenceGate can end a visit on this runtime too. With
    # the finish tool as the only output it sent tool_choice any (record 0037).
    turns = mock_turns([say("Let me think."), finish("success")])
    gateway = GatewayStandIn()
    with mock_provider(turns) as (_, url):
        outcome = asyncio.run(runtime(url, gateway).run_phase(spec(), PhaseHooks()))
    assert outcome.trigger == "success"
    assert outcome.stats.turns == 2
    assert [s.body.get("tool_choice") for s in gateway.sent] == [{"type": "auto"}] * 2
    reprompt = json.dumps(gateway.sent[1].body["messages"][-1])
    assert REPROMPT in reprompt
