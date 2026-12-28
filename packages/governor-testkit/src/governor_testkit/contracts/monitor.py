"""The ``Monitor`` contract (architecture 6; the contract in ``governor_core.ports.monitor``)."""

from __future__ import annotations

import asyncio

import pytest

from governor_core.ports.model import ModelRequest, ModelResponse, StopReason
from governor_core.ports.monitor import Monitor, Span, SpanKind
from governor_core.types.messages import Message, Role, Section, Source
from governor_testkit.contracts._support import run

__all__ = ["MonitorContract"]


class _Boom(Exception):
    pass


def _model_call() -> tuple[ModelRequest, ModelResponse]:
    request = ModelRequest(
        model="contract-model",
        messages=(
            Message(role=Role.USER, content=(Section(text="hi", source=Source.INSTRUCTION),)),
        ),
        max_tokens=16,
    )
    response = ModelResponse(
        message=Message(role=Role.ASSISTANT, content=(Section(text="hello", source=Source.MODEL),)),
        stop_reason=StopReason.END_TURN,
        model="contract-model",
    )
    return request, response


class MonitorContract:
    """Subclass as ``Test<Adapter>Monitor`` and override the ``monitor`` fixture."""

    @pytest.fixture
    def monitor(self) -> Monitor:
        raise NotImplementedError("override the monitor fixture with the adapter under test")

    def test_satisfies_the_protocol(self, monitor: Monitor) -> None:
        assert isinstance(monitor, Monitor)

    def test_span_yields_a_span_that_accepts_every_call(self, monitor: Monitor) -> None:
        request, response = _model_call()
        with monitor.span("contract", SpanKind.LLM, attributes={"governor.phase": "P"}) as span:
            assert isinstance(span, Span)
            span.set_input({"a": [1, 2.5, None, True]})
            span.set_output("out")
            span.set_attributes({"governor.turn": 1})
            span.record_model_call(request, response)
            span.record_error("a recorded error does not raise")
            span.record_error(ValueError("nor does an exception"))

    def test_an_exception_in_the_body_propagates_unchanged(self, monitor: Monitor) -> None:
        error = _Boom("boom")
        with pytest.raises(_Boom) as caught, monitor.span("contract", SpanKind.TOOL):
            raise error
        assert caught.value is error

    def test_spans_nest_for_every_kind(self, monitor: Monitor) -> None:
        with monitor.span("run", SpanKind.RUN), monitor.span("phase", SpanKind.PHASE):
            for kind in (SpanKind.LLM, SpanKind.TOOL, SpanKind.DECISION):
                with monitor.span(kind.value, kind):
                    pass

    def test_spans_survive_await_points(self, monitor: Monitor) -> None:
        async def body() -> None:
            with monitor.span("phase", SpanKind.PHASE):
                await asyncio.sleep(0)
                with monitor.span("tool", SpanKind.TOOL):
                    await asyncio.sleep(0)

        run(body())

    def test_inject_writes_only_strings(self, monitor: Monitor) -> None:
        outside: dict[str, str] = {}
        monitor.inject(outside)
        inside: dict[str, str] = {}
        with monitor.span("phase", SpanKind.PHASE):
            monitor.inject(inside)
        for carrier in (outside, inside):
            # The static type says str; an adapter could still write another type.
            values: list[object] = [*carrier.keys(), *carrier.values()]
            assert all(isinstance(v, str) for v in values)

    def test_attach_accepts_any_carrier_and_never_raises(self, monitor: Monitor) -> None:
        carriers: list[dict[str, str]] = [
            {},
            {"traceparent": "not a traceparent"},
            {"traceparent": f"00-{'a' * 32}-{'b' * 16}-01", "unrelated": "x"},
        ]
        for carrier in carriers:
            with monitor.attach(carrier), monitor.span("tool", SpanKind.TOOL):
                pass

    def test_an_empty_or_malformed_carrier_keeps_the_current_span(self, monitor: Monitor) -> None:
        for carrier in ({}, {"traceparent": "not a traceparent"}):
            outer: dict[str, str] = {}
            inner: dict[str, str] = {}
            with monitor.span("phase", SpanKind.PHASE):
                monitor.inject(outer)
                with monitor.attach(carrier), monitor.span("tool", SpanKind.TOOL):
                    monitor.inject(inner)
            if "traceparent" in outer:
                assert inner["traceparent"].split("-")[1] == outer["traceparent"].split("-")[1]

    def test_attach_continues_the_carriers_trace(self, monitor: Monitor) -> None:
        trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
        remote = {"traceparent": f"00-{trace_id}-00f067aa0ba902b7-01"}
        inside: dict[str, str] = {}
        with monitor.attach(remote), monitor.span("tool", SpanKind.TOOL):
            monitor.inject(inside)
        # A monitor that writes no context (the null one) has nothing to check.
        if "traceparent" in inside:
            assert inside["traceparent"].split("-")[1] == trace_id
            assert inside["traceparent"].split("-")[2] != "00f067aa0ba902b7"

    def test_attach_is_scoped_to_its_body(self, monitor: Monitor) -> None:
        remote = {"traceparent": f"00-{'c' * 32}-{'d' * 16}-01"}
        with monitor.attach(remote):
            pass
        after: dict[str, str] = {}
        with monitor.span("phase", SpanKind.PHASE):
            monitor.inject(after)
        if "traceparent" in after:
            assert after["traceparent"].split("-")[1] != "c" * 32

    def test_shutdown_is_idempotent(self, monitor: Monitor) -> None:
        monitor.shutdown()
        monitor.shutdown()
