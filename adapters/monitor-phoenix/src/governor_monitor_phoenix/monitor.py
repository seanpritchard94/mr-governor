"""The Phoenix ``Monitor``: OpenInference spans exported over OTLP/HTTP.

Ported from GOVERNOR's ``monitoring/phoenix.py``. This is the only module that
knows about OpenTelemetry and the OpenInference conventions. mr-governor's
vocabulary (:class:`~governor_core.ports.monitor.SpanKind`, the
``governor.*`` attributes of :mod:`governor_core.telemetry`) is translated to
OpenInference span kinds and attribute names, so Phoenix renders model calls,
tool calls and token counts natively and its evaluators can read them.

Changes from GOVERNOR (review queue, 1.6):

- The provider is built from the OpenTelemetry SDK directly, not
  ``phoenix.otel.register``, so nothing is read from ``PHOENIX_*``
  environment variables (configuration comes only from
  :class:`~governor_monitor_phoenix.options.PhoenixOptions`), and a private
  CA can verify an HTTPS endpoint. The provider stays private, as before:
  it is never set as the global tracer provider.
- ``record_model_call`` reads the port's own request and response types.
  ``llm.provider`` and ``llm.system`` are no longer set, because the worker
  talks to a gateway and does not know the provider.
- :meth:`PhoenixMonitor.inject` writes the W3C ``traceparent`` of the current
  span (architecture 7.4).

Trace propagation (plan 3.4, decision record 0039): :meth:`PhoenixMonitor.attach`
continues a carrier's trace, :meth:`PhoenixMonitor.trace_asgi` wraps an ASGI
app in OpenTelemetry's server middleware, and :meth:`PhoenixMonitor.from_options`
instruments every ``httpx2`` client in the process, so each outgoing request
carries ``traceparent``. All three use this monitor's own tracer provider and
the W3C propagator; the provider is still never made the global one.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import AbstractContextManager, contextmanager, suppress
from typing import TYPE_CHECKING

from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import (
    MessageAttributes,
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
    ToolCallAttributes,
)
from opentelemetry import context as otel_context
from opentelemetry import propagate
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.asgi import OpenTelemetryMiddleware
from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode, get_current_span
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.util.types import AttributeValue

from governor_core.ports.model import ModelRequest, ModelResponse
from governor_core.ports.monitor import AsgiApp, NoopSpan, Span, SpanKind
from governor_core.telemetry import MODEL, RUN_ID
from governor_core.types.json import JsonValue
from governor_core.types.messages import Message, Section, ToolResultBlock, ToolUseBlock
from governor_monitor_phoenix.content import CaptureContent, ContentPolicy
from governor_monitor_phoenix.options import PhoenixOptions

if TYPE_CHECKING:
    from opentelemetry.trace import Span as OtelSpan
    from opentelemetry.trace import Tracer

__all__ = ["KIND_MAP", "PhoenixMonitor", "instrument_http_clients"]

_log = logging.getLogger(__name__)

KIND_MAP: Mapping[SpanKind, OpenInferenceSpanKindValues] = {
    SpanKind.RUN: OpenInferenceSpanKindValues.CHAIN,
    SpanKind.PHASE: OpenInferenceSpanKindValues.AGENT,
    SpanKind.LLM: OpenInferenceSpanKindValues.LLM,
    SpanKind.TOOL: OpenInferenceSpanKindValues.TOOL,
    SpanKind.DECISION: OpenInferenceSpanKindValues.DECISION,
    SpanKind.GUARD: OpenInferenceSpanKindValues.GUARDRAIL,
}
"""mr-governor span kinds as Phoenix sees them (``span_kind`` in an eval filter)."""

_INPUT = "llm.input_messages"
_OUTPUT = "llm.output_messages"
_PROPAGATOR = TraceContextTextMapPropagator()
_UNTRACED_PATHS = "healthz"
"""Health probes arrive every few seconds; they get no server span."""


class _Swallow:
    """Logs an adapter failure once per operation and never raises into the run."""

    def __init__(self) -> None:
        self._warned: set[str] = set()

    def __call__(self, op: str) -> None:
        if op not in self._warned:
            self._warned.add(op)
            _log.warning(
                "Phoenix monitoring: %s failed; telemetry may be incomplete.", op, exc_info=True
            )


def _otel_value(value: JsonValue) -> AttributeValue:
    """Coerce ``value`` to a type OpenTelemetry accepts as an attribute."""
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return [v for v in value if isinstance(v, str)]
    return json.dumps(value, default=str)


def _text_of(blocks: tuple[Section, ...] | tuple[object, ...]) -> str:
    return "\n".join(b.text for b in blocks if isinstance(b, Section))


class _PhoenixSpan:
    """Adapts one OpenTelemetry span to the port's ``Span``."""

    def __init__(
        self, span: OtelSpan, kind: SpanKind, policy: ContentPolicy, swallow: _Swallow
    ) -> None:
        self._span = span
        self._kind = kind
        self._policy = policy
        self._swallow = swallow

    def _put_text(self, key: str, mime_key: str, value: JsonValue) -> str | None:
        """Record ``value`` as text under ``key``; return the text, or ``None`` when off."""
        text = self._policy.text(value)
        if text is None:
            return None
        self._span.set_attribute(key, text)
        mime = (
            OpenInferenceMimeTypeValues.TEXT
            if isinstance(value, str)
            else OpenInferenceMimeTypeValues.JSON
        )
        self._span.set_attribute(mime_key, mime.value)
        return text

    def set_input(self, value: JsonValue) -> None:
        try:
            text = self._put_text(SpanAttributes.INPUT_VALUE, SpanAttributes.INPUT_MIME_TYPE, value)
            if self._kind is SpanKind.TOOL and text is not None:
                self._span.set_attribute(SpanAttributes.TOOL_PARAMETERS, text)
        except Exception:
            self._swallow("set_input")

    def set_output(self, value: JsonValue) -> None:
        try:
            self._put_text(SpanAttributes.OUTPUT_VALUE, SpanAttributes.OUTPUT_MIME_TYPE, value)
        except Exception:
            self._swallow("set_output")

    def set_attributes(self, attributes: Mapping[str, JsonValue]) -> None:
        try:
            for key, value in attributes.items():
                if value is None:
                    continue
                self._span.set_attribute(key, _otel_value(value))
                if key == RUN_ID:
                    self._span.set_attribute(SpanAttributes.SESSION_ID, str(value))
                elif key == MODEL:
                    # Lets Phoenix show the model on the run's top-level span.
                    # No token counts go with it, so it adds nothing to cost.
                    self._span.set_attribute(SpanAttributes.LLM_MODEL_NAME, str(value))
        except Exception:
            self._swallow("set_attributes")

    def record_model_call(self, request: ModelRequest, response: ModelResponse) -> None:
        try:
            self._record_model_call(request, response)
        except Exception:
            self._swallow("record_model_call")

    def _record_model_call(self, request: ModelRequest, response: ModelResponse) -> None:
        s = self._span
        usage = response.usage
        # The port's input count excludes cache reads and writes; OpenInference
        # wants the full prompt size, with the cache split out as detail.
        prompt = usage.total_input_tokens
        s.set_attribute(SpanAttributes.LLM_MODEL_NAME, response.model)
        s.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_PROMPT, prompt)
        s.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, usage.output_tokens)
        s.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_TOTAL, prompt + usage.output_tokens)
        s.set_attribute(
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, usage.cache_read_tokens
        )
        s.set_attribute(
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, usage.cache_write_tokens
        )
        s.set_attribute(SpanAttributes.LLM_FINISH_REASON, response.stop_reason.value)
        s.set_attribute("governor.cost_usd", float(response.cost.usd))

        index = 0
        if request.system:
            index = self._put_message(_INPUT, index, "system", _text_of(request.system))
        for message in self._policy.tail(request.messages):
            index = self._put_input_message(index, message)
        self._put_output(response.message)

    def _put_message(self, prefix: str, index: int, role: str, content: str) -> int:
        base = f"{prefix}.{index}."
        self._span.set_attribute(base + MessageAttributes.MESSAGE_ROLE, role)
        text = self._policy.text(content)
        if text is not None:
            self._span.set_attribute(base + MessageAttributes.MESSAGE_CONTENT, text)
        return index + 1

    def _put_tool_calls(self, prefix: str, index: int, calls: list[ToolUseBlock]) -> None:
        for j, use in enumerate(calls):
            base = f"{prefix}.{index}.{MessageAttributes.MESSAGE_TOOL_CALLS}.{j}."
            self._span.set_attribute(base + ToolCallAttributes.TOOL_CALL_ID, use.call.id)
            self._span.set_attribute(
                base + ToolCallAttributes.TOOL_CALL_FUNCTION_NAME, use.call.name
            )
            arguments = self._policy.text(use.call.arguments)
            if arguments is not None:
                self._span.set_attribute(
                    base + ToolCallAttributes.TOOL_CALL_FUNCTION_ARGUMENTS_JSON, arguments
                )

    def _put_input_message(self, index: int, message: Message) -> int:
        texts = [b.text for b in message.content if isinstance(b, Section)]
        uses = [b for b in message.content if isinstance(b, ToolUseBlock)]
        results = [b for b in message.content if isinstance(b, ToolResultBlock)]
        if texts or uses or not results:
            self._put_tool_calls(_INPUT, index, uses)
            index = self._put_message(_INPUT, index, message.role.value, "\n".join(texts))
        for block in results:
            base = f"{_INPUT}.{index}."
            self._span.set_attribute(base + MessageAttributes.MESSAGE_TOOL_CALL_ID, block.call_id)
            index = self._put_message(_INPUT, index, "tool", block.result.text)
        return index

    def _put_output(self, message: Message) -> None:
        text = _text_of(message.content)
        self._put_message(_OUTPUT, 0, "assistant", text)
        self._put_tool_calls(
            _OUTPUT, 0, [b for b in message.content if isinstance(b, ToolUseBlock)]
        )
        self._put_text(SpanAttributes.OUTPUT_VALUE, SpanAttributes.OUTPUT_MIME_TYPE, text)

    def record_error(self, error: BaseException | str) -> None:
        # Error text can carry data values or long tracebacks, so it goes
        # through the same content policy as every other payload.
        try:
            text = self._policy.text(str(error))
            if isinstance(error, BaseException):
                if self._policy.level is CaptureContent.FULL:
                    # Full capture keeps the stack trace too.
                    self._span.record_exception(error)
                else:
                    attrs: dict[str, AttributeValue] = {"exception.type": type(error).__qualname__}
                    if text is not None:
                        attrs["exception.message"] = text
                    self._span.add_event("exception", attrs)
            self._span.set_status(Status(StatusCode.ERROR, text or ""))
        except Exception:
            self._swallow("record_error")

    def add_event(self, name: str, attributes: Mapping[str, JsonValue]) -> None:
        # Event attributes are metadata (a guard's name, its verdict's kind and
        # reason), never the screened content, so no content policy applies.
        try:
            self._span.add_event(
                name, {k: _otel_value(v) for k, v in attributes.items() if v is not None}
            )
        except Exception:
            self._swallow("add_event")


class PhoenixMonitor:
    """A ``Monitor`` that exports OpenInference-flavoured spans to Phoenix."""

    def __init__(
        self, tracer_provider: TracerProvider, policy: ContentPolicy, *, traces_http: bool = False
    ) -> None:
        self._provider = tracer_provider
        self._tracer: Tracer = tracer_provider.get_tracer("governor")
        self._policy = policy
        self._swallow = _Swallow()
        self._closed = False
        # Whether this monitor instrumented the process's httpx2 clients, so
        # shutdown undoes it and no client keeps tracing into a closed provider.
        self._traces_http = traces_http

    @classmethod
    def from_options(cls, options: PhoenixOptions) -> PhoenixMonitor:
        if options.ca_file is not None and not options.ca_file.is_file():
            raise FileNotFoundError(f"Phoenix CA file not found: {options.ca_file}")
        provider = TracerProvider(
            resource=Resource.create({ResourceAttributes.PROJECT_NAME: options.project_name})
        )
        exporter = OTLPSpanExporter(
            endpoint=str(options.endpoint),
            certificate_file=str(options.ca_file) if options.ca_file is not None else None,
            timeout=options.export_timeout_seconds,
        )
        # Batched, so exporting never blocks a run. Kept private: the provider
        # is not set as the global one, so other OpenTelemetry users in the
        # process (the MCP SDK, say) do not export into this project.
        provider.add_span_processor(BatchSpanProcessor(exporter))
        traces_http = bool(options.trace_http and instrument_http_clients(provider))
        return cls(provider, options.content_policy(), traces_http=traces_http)

    def span(
        self,
        name: str,
        kind: SpanKind,
        *,
        attributes: Mapping[str, JsonValue] | None = None,
    ) -> AbstractContextManager[Span]:
        return self._span(name, kind, attributes)

    @contextmanager
    def _span(
        self, name: str, kind: SpanKind, attributes: Mapping[str, JsonValue] | None
    ) -> Iterator[Span]:
        try:
            cm = self._tracer.start_as_current_span(
                name, record_exception=False, set_status_on_exception=False
            )
            otel_span = cm.__enter__()
        except Exception:
            self._swallow("start span")
            yield NoopSpan()
            return

        wrapped = _PhoenixSpan(otel_span, kind, self._policy, self._swallow)
        try:
            otel_span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, KIND_MAP[kind].value)
            if kind is SpanKind.TOOL:
                otel_span.set_attribute(SpanAttributes.TOOL_NAME, name)
            if attributes:
                wrapped.set_attributes(attributes)
        except Exception:
            self._swallow("span setup")

        try:
            yield wrapped
        except BaseException as exc:
            # The span records the body's exception through the content
            # policy; the bare ``raise`` is the only source of propagation.
            wrapped.record_error(exc)
            with suppress(Exception):
                cm.__exit__(None, None, None)
            raise
        else:
            try:
                cm.__exit__(None, None, None)
            except Exception:
                self._swallow("end span")

    def inject(self, carrier: MutableMapping[str, str]) -> None:
        try:
            _PROPAGATOR.inject(carrier)
        except Exception:
            self._swallow("inject")

    def attach(self, carrier: Mapping[str, str]) -> AbstractContextManager[None]:
        return self._attach(carrier)

    @contextmanager
    def _attach(self, carrier: Mapping[str, str]) -> Iterator[None]:
        token = None
        try:
            extracted = _PROPAGATOR.extract(dict(carrier))
            # An empty or malformed carrier attaches nothing (the port's
            # contract): the current context, and any span in it, stays.
            if get_current_span(extracted).get_span_context().is_valid:
                token = otel_context.attach(extracted)
        except Exception:
            self._swallow("attach")
        try:
            yield
        finally:
            if token is not None:
                try:
                    otel_context.detach(token)
                except Exception:
                    self._swallow("detach")

    def trace_asgi(self, app: AsgiApp) -> AsgiApp:
        """``app`` with a server span per request, continuing the caller's ``traceparent``."""
        return OpenTelemetryMiddleware(
            app,
            excluded_urls=_UNTRACED_PATHS,
            tracer_provider=self._provider,
            # One span per request, not one per ASGI message (an event
            # stream would otherwise add a span per event sent).
            exclude_spans=["receive", "send"],
        )

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._traces_http:
                HTTPX2ClientInstrumentor().uninstrument()
        except Exception:
            self._swallow("uninstrument")
        try:
            self._provider.force_flush()
            self._provider.shutdown()
        except Exception:
            self._swallow("shutdown")


def instrument_http_clients(provider: TracerProvider) -> bool:
    """Trace every ``httpx2`` client in the process against ``provider``.

    Each request gets a client span and a W3C ``traceparent`` header naming
    it, so the next hop (the gateway, the worker, the engine) continues the
    trace. The global propagator is set to W3C trace context only, whatever
    ``OTEL_PROPAGATORS`` says, so nothing else (baggage) leaves the process.
    Instrumenting is process-wide and happens once: a second monitor in the
    same process keeps the first one's provider. Returns whether this call
    instrumented, so only that monitor's shutdown undoes it.
    """
    propagate.set_global_textmap(_PROPAGATOR)
    instrumentor = HTTPX2ClientInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        return False
    instrumentor.instrument(tracer_provider=provider)
    return True
