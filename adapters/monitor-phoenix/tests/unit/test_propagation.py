"""Trace propagation (plan 3.4): attach, ASGI server spans and httpx2 client spans.

Each test uses a private tracer provider with an in-memory exporter, as the
adapter does in production; none sets the global provider.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import httpx2
import pytest
from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind as OtelSpanKind
from pydantic import HttpUrl
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from governor_core.ports.monitor import AsgiTracing, NoopMonitor, SpanKind
from governor_monitor_phoenix.content import CaptureContent, ContentPolicy
from governor_monitor_phoenix.monitor import PhoenixMonitor, instrument_http_clients
from governor_monitor_phoenix.options import PhoenixOptions

_TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"
_PARENT = "00f067aa0ba902b7"
_CARRIER = {"traceparent": f"00-{_TRACE}-{_PARENT}-01"}


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def provider(exporter: InMemorySpanExporter) -> TracerProvider:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider


@pytest.fixture
def monitor(provider: TracerProvider) -> PhoenixMonitor:
    return PhoenixMonitor(provider, ContentPolicy(CaptureContent.FULL, max_chars=200))


def _hex_trace(span: ReadableSpan) -> str:
    assert span.context is not None
    return format(span.context.trace_id, "032x")


def _hex_parent(span: ReadableSpan) -> str | None:
    return format(span.parent.span_id, "016x") if span.parent is not None else None


def test_attach_makes_the_carrier_the_parent(
    monitor: PhoenixMonitor, exporter: InMemorySpanExporter
) -> None:
    with monitor.attach(_CARRIER), monitor.span("grid_search", SpanKind.TOOL):
        pass
    (span,) = exporter.get_finished_spans()
    assert _hex_trace(span) == _TRACE
    assert _hex_parent(span) == _PARENT
    assert span.parent is not None and span.parent.is_remote


def test_attach_ends_with_its_body(monitor: PhoenixMonitor, exporter: InMemorySpanExporter) -> None:
    with monitor.attach(_CARRIER):
        pass
    with monitor.span("later", SpanKind.TOOL):
        pass
    (span,) = exporter.get_finished_spans()
    assert _hex_trace(span) != _TRACE
    assert span.parent is None


def test_a_malformed_carrier_starts_a_new_trace(
    monitor: PhoenixMonitor, exporter: InMemorySpanExporter
) -> None:
    with monitor.attach({"traceparent": "00-zz-yy-01"}), monitor.span("t", SpanKind.TOOL):
        pass
    (span,) = exporter.get_finished_spans()
    assert span.parent is None


def test_attach_is_per_task(monitor: PhoenixMonitor, exporter: InMemorySpanExporter) -> None:
    other = {"traceparent": f"00-{'1' * 32}-{'2' * 16}-01"}

    async def visit(carrier: dict[str, str], name: str) -> None:
        with monitor.attach(carrier):
            await asyncio.sleep(0)
            with monitor.span(name, SpanKind.TOOL):
                await asyncio.sleep(0)

    async def both() -> None:
        await asyncio.gather(visit(_CARRIER, "a"), visit(other, "b"))

    asyncio.run(both())
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert _hex_trace(spans["a"]) == _TRACE
    assert _hex_trace(spans["b"]) == "1" * 32


def test_the_null_monitor_traces_no_asgi_app() -> None:
    assert not isinstance(NoopMonitor(), AsgiTracing)


def _app() -> Starlette:
    async def hello(request: Request) -> Response:
        return JSONResponse({"traceparent": request.headers.get("traceparent")})

    async def healthz(request: Request) -> Response:
        return PlainTextResponse("ok")

    return Starlette(routes=[Route("/hello", hello, methods=["POST"]), Route("/healthz", healthz)])


def test_trace_asgi_continues_the_callers_traceparent(
    monitor: PhoenixMonitor, exporter: InMemorySpanExporter
) -> None:
    assert isinstance(monitor, AsgiTracing)
    traced = monitor.trace_asgi(_app())

    async def call() -> None:
        transport = httpx2.ASGITransport(app=traced)
        async with httpx2.AsyncClient(transport=transport, base_url="http://worker") as client:
            assert (await client.post("/hello", headers=_CARRIER)).status_code == 200
            assert (await client.get("/healthz")).status_code == 200

    asyncio.run(call())
    spans = exporter.get_finished_spans()
    assert len(spans) == 1, "one span per request, none per ASGI message or health probe"
    servers = [s for s in spans if s.kind is OtelSpanKind.SERVER]
    (server,) = servers
    assert _hex_trace(server) == _TRACE
    assert _hex_parent(server) == _PARENT


@pytest.fixture
def instrumented(provider: TracerProvider) -> Iterator[None]:
    instrumentor = HTTPX2ClientInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()
    instrument_http_clients(provider)
    try:
        yield
    finally:
        HTTPX2ClientInstrumentor().uninstrument()


def test_http_clients_carry_the_current_span(
    monitor: PhoenixMonitor, exporter: InMemorySpanExporter, instrumented: None
) -> None:
    # A real transport, served by a local ASGI-free server: the instrumentor
    # patches httpx2's own transports, so a mock transport would bypass it.
    seen: list[str | None] = []

    async def call() -> None:
        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            head = (await reader.readuntil(b"\r\n\r\n")).decode()
            headers = dict(line.split(": ", 1) for line in head.split("\r\n")[1:] if ": " in line)
            seen.append({k.lower(): v for k, v in headers.items()}.get("traceparent"))
            writer.write(b"HTTP/1.1 204 No Content\r\ncontent-length: 0\r\n\r\n")
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server, httpx2.AsyncClient() as client:
            with monitor.attach(_CARRIER), monitor.span("tool", SpanKind.TOOL):
                await client.get(f"http://127.0.0.1:{port}/x")

    asyncio.run(call())
    spans = {s.kind: s for s in exporter.get_finished_spans()}
    client_span = spans[OtelSpanKind.CLIENT]
    tool_span = spans[OtelSpanKind.INTERNAL]
    assert _hex_trace(client_span) == _TRACE
    assert client_span.parent is not None and tool_span.context is not None
    assert client_span.parent.span_id == tool_span.context.span_id
    assert client_span.context is not None
    assert seen == [f"00-{_TRACE}-{format(client_span.context.span_id, '016x')}-01"]


def test_shutdown_undoes_the_http_instrumentation_it_made() -> None:
    instrumentor = HTTPX2ClientInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()
    options = PhoenixOptions(endpoint=HttpUrl("http://127.0.0.1:9/v1/traces"))
    first = PhoenixMonitor.from_options(options)
    second = PhoenixMonitor.from_options(options)
    assert instrumentor.is_instrumented_by_opentelemetry
    second.shutdown()
    assert instrumentor.is_instrumented_by_opentelemetry, (
        "only the monitor that instrumented undoes it"
    )
    first.shutdown()
    assert not instrumentor.is_instrumented_by_opentelemetry


def test_an_empty_carrier_keeps_the_current_span(
    monitor: PhoenixMonitor, exporter: InMemorySpanExporter
) -> None:
    with monitor.span("phase", SpanKind.PHASE), monitor.attach({}):
        with monitor.span("tool", SpanKind.TOOL):
            pass
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert spans["tool"].parent is not None
    assert spans["phase"].context is not None
    assert spans["tool"].parent.span_id == spans["phase"].context.span_id
