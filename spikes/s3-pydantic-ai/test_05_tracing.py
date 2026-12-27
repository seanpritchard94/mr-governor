"""S3 row: trace propagation through Pydantic AI's HTTP clients (architecture 7.4).

The engine's phase span context arrives in PhaseSpec as a W3C carrier. The worker must
(a) parent its own spans under it and (b) send `traceparent` on every request to both
gateway listeners, so gateway spans nest under the phase span in Phoenix.
"""

from __future__ import annotations

from typing import Any

import httpx2
import pytest
from opentelemetry import propagate, trace
from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai.models.instrumented import InstrumentationSettings

from adapter import RunState, build_agent, build_model, build_toolset, run_phase
from conftest import make_spec
from fake_gateway import STATE, anthropic_reply, tool_use

pytestmark = pytest.mark.anyio


def script() -> None:
    STATE.llm_script[:] = [
        anthropic_reply([tool_use("get_stats", {"dataset": "train"})], stop_reason="tool_use"),
        anthropic_reply(
            [tool_use("signal_transition", {"trigger": "success", "reasoning": "ok"})], stop_reason="tool_use"
        ),
    ]


def engine_phase_span() -> tuple[str, dict[str, str]]:
    """What the engine does: start the phase span and inject it into the PhaseSpec carrier."""
    engine = TracerProvider()
    with engine.get_tracer("engine").start_as_current_span("governor.phase Modeling") as span:
        carrier: dict[str, str] = {}
        propagate.inject(carrier)
        trace_id = format(span.get_span_context().trace_id, "032x")
    return trace_id, carrier


def trace_ids(requests: list[dict[str, Any]]) -> set[str | None]:
    return {
        r["headers"].get("traceparent", "-").split("-")[1] if "traceparent" in r["headers"] else None for r in requests
    }


async def test_request_hook_sends_traceparent_to_both_listeners(gateway: Any) -> None:
    script()
    trace_id, carrier = engine_phase_span()
    outcome = await run_phase(make_spec(gateway, span_context=carrier), [])
    assert outcome.trigger == "success"
    assert trace_ids(STATE.llm_requests) == {trace_id}
    assert trace_ids([r for r in STATE.mcp_requests if r["method"] == "POST"]) == {trace_id}


async def test_agent_spans_nest_under_the_phase_span(gateway: Any) -> None:
    """With Pydantic AI's own OTel instrumentation on, its run, model and tool spans join the
    phase trace, and the traceparent on each request names one of them as the parent."""
    script()
    exporter = InMemorySpanExporter()
    worker = TracerProvider()
    worker.add_span_processor(SimpleSpanProcessor(exporter))
    trace_id, carrier = engine_phase_span()
    spec = make_spec(gateway, span_context=carrier)

    from opentelemetry import context as otel_context

    from adapter import build_http_client

    client = build_http_client(spec)
    state = RunState(spec=spec)
    agent = build_agent(spec, [], model=build_model(spec, client), toolset=build_toolset(spec, client))
    agent.instrument = InstrumentationSettings(tracer_provider=worker, include_content=False)
    token = otel_context.attach(propagate.extract(spec.span_context))
    try:
        await agent.run(spec.user_prompt, deps=state)
    finally:
        otel_context.detach(token)
        await client.aclose()

    spans = exporter.get_finished_spans()
    assert spans, "Pydantic AI emitted no spans"
    assert {format(s.context.trace_id, "032x") for s in spans} == {trace_id}
    span_ids = {format(s.context.span_id, "016x") for s in spans}
    names = {s.name for s in spans}
    assert any("chat" in n for n in names) and any("get_stats" in n for n in names), names
    llm_parents = {r["headers"]["traceparent"].split("-")[2] for r in STATE.llm_requests}
    assert llm_parents <= span_ids, "each LLM request is parented by a worker span (the chat span)"


async def test_otel_httpx2_instrumentation_also_works(gateway: Any) -> None:
    """The alternative to our request hook: OpenTelemetry's own httpx2 instrumentation, applied to
    the shared client. It both propagates and records a client span per request."""
    script()
    exporter = InMemorySpanExporter()
    worker = TracerProvider()
    worker.add_span_processor(SimpleSpanProcessor(exporter))
    trace_id, carrier = engine_phase_span()
    spec = make_spec(gateway, span_context=carrier)
    client = httpx2.AsyncClient(headers={"Authorization": f"Bearer {spec.phase_token}"}, timeout=30)
    HTTPX2ClientInstrumentor.instrument_client(client, tracer_provider=worker)
    try:
        outcome = await run_phase(spec, [], http_client=client)
    finally:
        HTTPX2ClientInstrumentor.uninstrument_client(client)
        await client.aclose()
    assert outcome.trigger == "success"
    assert trace_ids(STATE.llm_requests) == {trace_id}
    assert trace_ids([r for r in STATE.mcp_requests if r["method"] == "POST"]) == {trace_id}
    http_spans = [s for s in exporter.get_finished_spans() if s.kind == trace.SpanKind.CLIENT]
    assert len(http_spans) >= len(STATE.llm_requests) + 2


async def test_what_the_sdks_propagate_on_their_own(gateway: Any) -> None:
    """A control with a plain httpx2 client and no hook. Findings:
    * the Anthropic SDK (2.25) has its own OTel call span and sends `traceparent` itself;
    * the MCP client sends no `traceparent` header, but puts the trace context in each
      request's JSON-RPC `params._meta.traceparent` (MCP SDK 2.4). A gateway that reads
      only HTTP headers would not nest MCP spans without our hook."""
    script()
    trace_id, carrier = engine_phase_span()
    spec = make_spec(gateway, span_context=carrier)
    client = httpx2.AsyncClient(headers={"Authorization": f"Bearer {spec.phase_token}"}, timeout=30)
    try:
        await run_phase(spec, [], http_client=client)
    finally:
        await client.aclose()
    assert trace_ids(STATE.llm_requests) == {trace_id}
    posts = [r for r in STATE.mcp_requests if r["method"] == "POST"]
    assert trace_ids(posts) == {None}
    calls = [r for r in posts if r["rpc"].get("method") == "tools/call"]
    meta_ids = {r["rpc"]["params"]["_meta"]["traceparent"].split("-")[1] for r in calls}
    assert meta_ids == {trace_id}
