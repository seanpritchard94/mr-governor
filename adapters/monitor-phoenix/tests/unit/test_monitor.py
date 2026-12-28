"""The Phoenix adapter: OpenInference mapping, nesting, content policy, failure isolation.

Ported from GOVERNOR's ``tests/unit/test_monitoring_phoenix.py``, over the
port's own request and response types.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from governor_core.ports.model import ModelRequest, ModelResponse, StopReason
from governor_core.ports.monitor import Monitor, SpanKind
from governor_core.registry import AdapterOptionsError
from governor_core.telemetry import MODEL, RUN_ID
from governor_core.types.cost import Cost, Usage
from governor_core.types.messages import (
    Message,
    Role,
    Section,
    Source,
    ToolResultBlock,
    ToolUseBlock,
)
from governor_core.types.tools import ToolCall, ToolResult
from governor_monitor_phoenix import monitor as monitor_module
from governor_monitor_phoenix.content import CaptureContent, ContentPolicy
from governor_monitor_phoenix.loader import load
from governor_monitor_phoenix.monitor import PhoenixMonitor
from governor_monitor_phoenix.options import PhoenixOptions


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


def _monitor(
    exporter: InMemorySpanExporter, level: CaptureContent = CaptureContent.FULL
) -> PhoenixMonitor:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return PhoenixMonitor(provider, ContentPolicy(level, max_chars=20))


def _by_name(exporter: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    return {s.name: s for s in exporter.get_finished_spans()}


def _attrs(span: ReadableSpan) -> dict[str, Any]:
    # Any: OpenTelemetry attribute values (scalars and sequences of them).
    return dict(span.attributes or {})


def test_satisfies_monitor_protocol(exporter: InMemorySpanExporter) -> None:
    assert isinstance(_monitor(exporter), Monitor)


def test_span_kinds_map_to_openinference(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    for kind in SpanKind:
        with mon.span(kind.value, kind):
            pass
    spans = _by_name(exporter)
    assert _attrs(spans["run"])["openinference.span.kind"] == "CHAIN"
    assert _attrs(spans["phase"])["openinference.span.kind"] == "AGENT"
    assert _attrs(spans["llm"])["openinference.span.kind"] == "LLM"
    assert _attrs(spans["tool"])["openinference.span.kind"] == "TOOL"
    assert _attrs(spans["decision"])["openinference.span.kind"] == "DECISION"
    assert _attrs(spans["guard"])["openinference.span.kind"] == "GUARDRAIL"


def test_span_events_carry_their_attributes(exporter: InMemorySpanExporter) -> None:
    """guard-service's verdicts (plan 6.4): one event per verdict, None left out."""
    mon = _monitor(exporter)
    with mon.span("guard.webhook.request", SpanKind.GUARD) as span:
        span.add_event(
            "guard.verdict", {"governor.guard.verdict": "block", "reason": None, "ms": 1.5}
        )
    [event] = _by_name(exporter)["guard.webhook.request"].events
    assert event.name == "guard.verdict"
    assert dict(event.attributes or {}) == {"governor.guard.verdict": "block", "ms": 1.5}


def test_nesting_run_phase_tool(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    with (
        mon.span("wf", SpanKind.RUN),
        mon.span("phase", SpanKind.PHASE),
        mon.span("fit_xgboost", SpanKind.TOOL),
    ):
        pass
    spans = _by_name(exporter)
    assert len({s.context.trace_id for s in spans.values() if s.context}) == 1
    phase, tool, wf = spans["phase"], spans["fit_xgboost"], spans["wf"]
    assert phase.parent is not None and wf.context is not None
    assert phase.parent.span_id == wf.context.span_id
    assert tool.parent is not None and phase.context is not None
    assert tool.parent.span_id == phase.context.span_id


def test_tool_span_input_output_and_name(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    with mon.span("fit_xgboost", SpanKind.TOOL, attributes={"governor.phase": "Tuning"}) as span:
        span.set_input({"target_col": "y"})
        span.set_output("fit ok")
        span.set_attributes({"governor.metric.auc": 0.9, "skipped": None})
    attrs = _attrs(_by_name(exporter)["fit_xgboost"])
    assert attrs["tool.name"] == "fit_xgboost"
    assert attrs["input.value"] == '{"target_col": "y"}'
    assert attrs["input.mime_type"] == "application/json"
    assert attrs["tool.parameters"] == '{"target_col": "y"}'
    assert attrs["output.value"] == "fit ok"
    assert attrs["output.mime_type"] == "text/plain"
    assert attrs["governor.phase"] == "Tuning"
    assert attrs["governor.metric.auc"] == 0.9
    assert "skipped" not in attrs


def test_non_tool_input_does_not_set_tool_parameters(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    with mon.span("p", SpanKind.PHASE) as span:
        span.set_input({"a": 1})
    assert "tool.parameters" not in _attrs(_by_name(exporter)["p"])


def test_run_id_becomes_session_id(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    with mon.span("wf", SpanKind.RUN, attributes={RUN_ID: "2026-run-1"}):
        pass
    attrs = _attrs(_by_name(exporter)["wf"])
    assert attrs["session.id"] == "2026-run-1"
    assert attrs[RUN_ID] == "2026-run-1"


def test_model_is_also_published_as_llm_model_name(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    with mon.span("wf", SpanKind.RUN, attributes={MODEL: "claude-haiku-5-5"}):
        pass
    attrs = _attrs(_by_name(exporter)["wf"])
    assert attrs["llm.model_name"] == "claude-haiku-5-5"
    assert attrs[MODEL] == "claude-haiku-5-5"
    assert not any(k.startswith("llm.token_count") for k in attrs)


def test_list_and_dict_attributes_are_coerced(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    with mon.span(
        "wf",
        SpanKind.RUN,
        attributes={"phases": ["EDA", "Modeling"], "cfg": {"a": 1}, "mixed": [1, "a"]},
    ):
        pass
    attrs = _attrs(_by_name(exporter)["wf"])
    assert list(attrs["phases"]) == ["EDA", "Modeling"]
    assert attrs["cfg"] == '{"a": 1}'
    assert attrs["mixed"] == '[1, "a"]'


def _text(text: str, source: Source = Source.INSTRUCTION) -> Section:
    return Section(text=text, source=source)


def _llm_call(mon: PhoenixMonitor) -> None:
    fit = ToolCall(id="tu_1", name="ds-tools/fit_xgboost", arguments={"y": "t"})
    request = ModelRequest(
        model="claude-test",
        system=(_text("You are tuning."),),
        messages=(
            Message(role=Role.USER, content=(_text("first question"),)),
            Message(
                role=Role.ASSISTANT,
                content=(_text("calling a tool", Source.MODEL), ToolUseBlock(call=fit)),
            ),
            Message(
                role=Role.USER,
                content=(ToolResultBlock(call_id="tu_1", result=ToolResult(text="fit ok")),),
            ),
        ),
        max_tokens=64,
    )
    finish = ToolCall(id="tu_2", name="signal_transition", arguments={"trigger": "success"})
    response = ModelResponse(
        message=Message(
            role=Role.ASSISTANT,
            content=(_text("all done", Source.MODEL), ToolUseBlock(call=finish)),
        ),
        stop_reason=StopReason.TOOL_USE,
        model="claude-test",
        usage=Usage(
            input_tokens=100, output_tokens=30, cache_write_tokens=20, cache_read_tokens=400
        ),
        cost=Cost(usd=Decimal("0.0123")),
    )
    with mon.span("llm.complete", SpanKind.LLM) as span:
        span.record_model_call(request, response)


def test_llm_tokens_include_cache_and_split_out_detail(exporter: InMemorySpanExporter) -> None:
    _llm_call(_monitor(exporter))
    attrs = _attrs(_by_name(exporter)["llm.complete"])
    assert attrs["llm.model_name"] == "claude-test"
    assert attrs["llm.token_count.prompt"] == 520
    assert attrs["llm.token_count.completion"] == 30
    assert attrs["llm.token_count.total"] == 550
    assert attrs["llm.token_count.prompt_details.cache_read"] == 400
    assert attrs["llm.token_count.prompt_details.cache_write"] == 20
    assert attrs["llm.finish_reason"] == "tool_use"
    assert attrs["governor.cost_usd"] == 0.0123


def test_llm_messages_are_flattened_for_phoenix(exporter: InMemorySpanExporter) -> None:
    _llm_call(_monitor(exporter, CaptureContent.FULL))
    attrs = _attrs(_by_name(exporter)["llm.complete"])
    p = "llm.input_messages"
    assert attrs[f"{p}.0.message.role"] == "system"
    assert attrs[f"{p}.0.message.content"] == "You are tuning."
    assert attrs[f"{p}.1.message.role"] == "user"
    assert attrs[f"{p}.1.message.content"] == "first question"
    assert attrs[f"{p}.2.message.role"] == "assistant"
    assert attrs[f"{p}.2.message.content"] == "calling a tool"
    call = f"{p}.2.message.tool_calls.0.tool_call"
    assert attrs[f"{call}.function.name"] == "ds-tools/fit_xgboost"
    assert attrs[f"{call}.id"] == "tu_1"
    assert attrs[f"{call}.function.arguments"] == '{"y": "t"}'
    assert attrs[f"{p}.3.message.role"] == "tool"
    assert attrs[f"{p}.3.message.content"] == "fit ok"
    assert attrs[f"{p}.3.message.tool_call_id"] == "tu_1"
    o = "llm.output_messages.0.message"
    assert attrs[f"{o}.role"] == "assistant"
    assert attrs[f"{o}.content"] == "all done"
    assert attrs[f"{o}.tool_calls.0.tool_call.function.name"] == "signal_transition"
    assert attrs["output.value"] == "all done"


def test_truncated_policy_keeps_tail_of_messages(exporter: InMemorySpanExporter) -> None:
    _llm_call(_monitor(exporter, CaptureContent.TRUNCATED))
    attrs = _attrs(_by_name(exporter)["llm.complete"])
    # The system prompt, then only the newest two of the three messages.
    assert attrs["llm.input_messages.0.message.role"] == "system"
    assert attrs["llm.input_messages.1.message.role"] == "assistant"
    assert attrs["llm.input_messages.2.message.role"] == "tool"
    assert "llm.input_messages.3.message.role" not in attrs


def test_truncated_policy_cuts_long_content(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter, CaptureContent.TRUNCATED)  # max_chars=20
    with mon.span("t", SpanKind.TOOL) as span:
        span.set_output("x" * 100)
    out = _attrs(_by_name(exporter)["t"])["output.value"]
    assert out.startswith("x" * 20)
    assert "truncated, 100 chars total" in out


def test_off_policy_captures_no_content_but_keeps_numbers(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter, CaptureContent.OFF)
    _llm_call(mon)
    with mon.span("fit", SpanKind.TOOL) as span:
        span.set_input({"secret": 1})
        span.set_output("rows: secret")
    spans = _by_name(exporter)
    llm = _attrs(spans["llm.complete"])
    assert llm["llm.token_count.prompt"] == 520
    assert not any(k.endswith("message.content") for k in llm)
    assert not any(k.endswith("function.arguments") for k in llm)
    assert "output.value" not in llm
    tool = _attrs(spans["fit"])
    assert "input.value" not in tool
    assert "output.value" not in tool


def test_exception_propagates_and_marks_span_error(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    with pytest.raises(RuntimeError, match="boom"), mon.span("t", SpanKind.TOOL):
        raise RuntimeError("boom")
    span = _by_name(exporter)["t"]
    assert span.status.status_code is StatusCode.ERROR
    assert any(e.name == "exception" for e in span.events)


def test_a_body_exception_follows_the_content_policy(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter, CaptureContent.OFF)
    with pytest.raises(ValueError), mon.span("t", SpanKind.TOOL):
        raise ValueError("customer John Smith missing")
    span = _by_name(exporter)["t"]
    assert span.status.status_code is StatusCode.ERROR
    assert not span.status.description
    (event,) = [e for e in span.events if e.name == "exception"]
    assert dict(event.attributes or {}) == {"exception.type": "ValueError"}


def test_record_error_with_message_marks_span_error(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    with mon.span("t", SpanKind.TOOL) as span:
        span.record_error("Error: bad column")
    span_ = _by_name(exporter)["t"]
    assert span_.status.status_code is StatusCode.ERROR
    assert span_.status.description == "Error: bad column"


def test_record_error_text_follows_the_content_policy(exporter: InMemorySpanExporter) -> None:
    long_error = "Error: " + "secret value " * 10
    mon = _monitor(exporter, CaptureContent.TRUNCATED)
    with mon.span("t", SpanKind.TOOL) as span:
        span.record_error(long_error)
    description = _by_name(exporter)["t"].status.description or ""
    assert "truncated" in description
    assert len(description) < len(long_error) + 40


def test_record_error_off_keeps_no_error_text(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter, CaptureContent.OFF)
    with mon.span("t", SpanKind.TOOL) as span:
        span.record_error("Error: customer John Smith missing")
        span.record_error(ValueError("customer John Smith missing"))
    span_ = _by_name(exporter)["t"]
    assert span_.status.status_code is StatusCode.ERROR
    assert not span_.status.description
    (event,) = [e for e in span_.events if e.name == "exception"]
    assert dict(event.attributes or {}) == {"exception.type": "ValueError"}


def test_record_error_keeps_the_stack_trace_only_in_full_mode(
    exporter: InMemorySpanExporter,
) -> None:
    def event_attrs(level: CaptureContent) -> dict[str, Any]:
        exporter.clear()
        mon = _monitor(exporter, level)
        with mon.span("t", SpanKind.TOOL) as span:
            try:
                raise ValueError("boom")
            except ValueError as exc:
                span.record_error(exc)
        (event,) = [e for e in _by_name(exporter)["t"].events if e.name == "exception"]
        return dict(event.attributes or {})

    assert "exception.stacktrace" in event_attrs(CaptureContent.FULL)
    assert "exception.stacktrace" not in event_attrs(CaptureContent.TRUNCATED)


def test_span_can_stay_open_across_awaits_and_end_later(exporter: InMemorySpanExporter) -> None:
    # The engine holds a phase span open while the visit runs and on_phase_end decides.
    mon = _monitor(exporter)

    async def run() -> None:
        phase_cm = mon.span("phase.X", SpanKind.PHASE)
        phase = phase_cm.__enter__()
        with mon.span("child", SpanKind.TOOL):
            await asyncio.sleep(0)
        phase.set_attributes({"governor.phase.transition_trigger": "success"})
        assert "phase.X" not in _by_name(exporter)  # still open
        phase.set_attributes({"governor.phase.transition_trigger": "data_issue"})
        phase_cm.__exit__(None, None, None)

    asyncio.run(run())

    spans = _by_name(exporter)
    assert _attrs(spans["phase.X"])["governor.phase.transition_trigger"] == "data_issue"
    child, phase = spans["child"], spans["phase.X"]
    assert child.parent is not None and phase.context is not None
    assert child.parent.span_id == phase.context.span_id


def test_inject_writes_the_current_spans_traceparent(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    outside: dict[str, str] = {}
    mon.inject(outside)
    assert outside == {}
    carrier: dict[str, str] = {}
    with mon.span("phase", SpanKind.PHASE):
        mon.inject(carrier)
    span = _by_name(exporter)["phase"]
    assert span.context is not None
    trace_id = format(span.context.trace_id, "032x")
    span_id = format(span.context.span_id, "016x")
    # The flags byte says sampled (and, in newer SDKs, a random trace id).
    assert carrier["traceparent"].startswith(f"00-{trace_id}-{span_id}-")


class _BrokenTracer:
    def start_as_current_span(self, *a: object, **k: object) -> object:
        raise RuntimeError("tracer exploded")


def test_backend_failure_never_breaks_the_run(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    mon._tracer = _BrokenTracer()  # type: ignore[assignment]  # simulate a broken backend
    ran = False
    with mon.span("t", SpanKind.TOOL) as span:
        span.set_input("x")
        span.set_attributes({"a": 1})
        ran = True
    assert ran


def test_body_exception_still_propagates_when_backend_is_broken(
    exporter: InMemorySpanExporter,
) -> None:
    mon = _monitor(exporter)
    mon._tracer = _BrokenTracer()  # type: ignore[assignment]  # simulate a broken backend
    with pytest.raises(ValueError, match="real failure"), mon.span("t", SpanKind.TOOL):
        raise ValueError("real failure")


def test_shutdown_is_idempotent(exporter: InMemorySpanExporter) -> None:
    mon = _monitor(exporter)
    mon.shutdown()
    mon.shutdown()


# ----- options and loading -------------------------------------------------------------


def test_loader_builds_a_private_provider_from_options(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class _Exporter:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

        def export(self, spans: object) -> object:
            return None

        def shutdown(self) -> None:
            pass

        def force_flush(self, timeout_millis: int = 0) -> bool:
            return True

    instrumented: list[object] = []
    monkeypatch.setattr(monitor_module, "OTLPSpanExporter", _Exporter)
    # Instrumenting is process-wide; record it instead (test_propagation proves it).
    monkeypatch.setattr(monitor_module, "instrument_http_clients", instrumented.append)
    mon = load({"endpoint": "https://phoenix:6006/v1/traces", "project_name": "p"})
    assert isinstance(mon, PhoenixMonitor)
    assert instrumented == [mon._provider], "HTTP clients are traced against its own provider"
    assert seen["endpoint"] == "https://phoenix:6006/v1/traces"
    assert seen["certificate_file"] is None
    assert mon._provider.resource.attributes["openinference.project.name"] == "p"
    mon.shutdown()


def test_http_tracing_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    instrumented: list[object] = []
    monkeypatch.setattr(monitor_module, "instrument_http_clients", instrumented.append)
    load({"trace_http": False}).shutdown()
    assert instrumented == []


def test_default_options() -> None:
    options = PhoenixOptions()
    assert str(options.endpoint) == "http://localhost:6006/v1/traces"
    assert options.capture_content is CaptureContent.TRUNCATED
    assert options.content_policy() == ContentPolicy(CaptureContent.TRUNCATED, 2000)


def test_bad_options_are_fatal() -> None:
    with pytest.raises(AdapterOptionsError):
        load({"endpiont": "https://phoenix"})


def test_a_missing_ca_file_is_a_failed_start(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load({"ca_file": str(tmp_path / "missing.pem")})


# ----- content policy (GOVERNOR's TestContentPolicy) ------------------------------------


def test_policy_off_captures_nothing() -> None:
    policy = ContentPolicy(CaptureContent.OFF)
    assert policy.text("secret") is None
    assert list(policy.tail([1, 2, 3])) == []


def test_policy_truncated_cuts_long_text_and_keeps_tail() -> None:
    policy = ContentPolicy(CaptureContent.TRUNCATED, max_chars=10)
    out = policy.text("x" * 50)
    assert out is not None
    assert out.startswith("x" * 10)
    assert "truncated, 50 chars total" in out
    assert list(policy.tail([1, 2, 3, 4])) == [3, 4]


def test_policy_full_keeps_everything() -> None:
    policy = ContentPolicy(CaptureContent.FULL, max_chars=10)
    assert policy.text("x" * 50) == "x" * 50
    assert list(policy.tail([1, 2, 3, 4])) == [1, 2, 3, 4]


def test_policy_renders_non_strings_as_json() -> None:
    policy = ContentPolicy(CaptureContent.FULL)
    assert policy.text({"a": 1}) == '{"a": 1}'
    assert policy.text(None) is None
