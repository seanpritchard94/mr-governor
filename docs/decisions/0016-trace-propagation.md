# 0016: Trace propagation

As of 2026-12-27. Subphase 3.4.

## Context

Architecture 7.4 says trace context crosses every HTTP hop through OpenTelemetry's W3C propagator and HTTP client and server instrumentation, which the `Monitor` adapter configures against its own tracer provider, and that `Monitor` gains one method, `inject(carrier)`, for context carried in a payload, such as the phase span context in `PhaseSpec`. Milestone M3's exit is that worker and gateway spans nest under the engine's phase spans in Phoenix.

Before this change the engine injected its phase span into `PhaseSpec.span_context` (1.4), but nothing read it: the worker's tool spans were roots of their own traces, found only by their `governor.workflow_id` attribute (engine follow-ups item 2), and the gateway exported no spans.

## Decision

1. **`Monitor.attach(carrier)`**, a context manager, is the receiving end of `inject`. Spans opened inside its body (and HTTP calls the adapter traces) are children of the carrier's span; an empty or malformed carrier attaches nothing. This is a second method, where the architecture names one: `inject` alone cannot make a context current in another process, and the alternative, relying on the server instrumentation of `POST /phase-runs`, would parent a whole visit on a request span that ends when the request returns, and would tie nesting to one runtime's transport. The null monitor's `attach` is a no-op.
2. **The worker attaches `spec.span_context` around `run_phase`**, inside the visit's own asyncio task (`PhaseRunService._drive`), so the context is that visit's alone, and every runtime's spans opened in that task continue it without code of their own. Header propagation is another matter (item 4): it covers `httpx2` clients only, so a runtime whose SDKs use another HTTP client (Pydantic AI's, in Phase 7) must have that client instrumented too, or its gateway calls will not nest.
3. **The worker records an `LLM` span per model call**: each visit's `ModelClient` is wrapped in `Monitoring(monitor, SpanKind.LLM)` (`complete` only) with the visit's run, phase and visit (`visit_attributes`, as on its tool spans), so the worker's `RuntimeFactory` now takes the visit's spec as well as its bus, so model calls show up under their phase with the request and response (architecture 7.4: mr-governor's own LLM span is the record evaluators score).
4. **HTTP clients: `httpx2`, process-wide.** `PhoenixMonitor.from_options` calls `instrument_http_clients(provider)`: OpenTelemetry's `HTTPX2ClientInstrumentor` against the monitor's private provider, and the global propagator set to W3C trace context only (so no baggage leaves the process, whatever `OTEL_PROPAGATORS` says). The provider is still never the global one. The option `trace_http` (default on) turns it off. Every request then carries `traceparent` as a header, which is what agentgateway continues (spike S2). The MCP SDK's client puts the context only in `params._meta` (spike S3); the header makes MCP calls nest whatever the gateway does with `_meta`.
5. **HTTP servers: an optional protocol, `AsgiTracing`** (`trace_asgi(app)`) in `governor_core.ports.monitor`, with `traced_asgi(monitor, app)`. A composition root wraps its ASGI app when its monitor satisfies the protocol; the Phoenix adapter wraps it in OpenTelemetry's ASGI middleware (one span per request, `/healthz` excluded). It is a separate protocol rather than a `Monitor` method (interface segregation): a monitor that cannot trace a server need not pretend to. The engine and the worker use it.
6. **agentgateway exports its spans to Phoenix**: `frontendPolicies.tracing` with `host: phoenix:6006`, `protocol: http`, `backendTLS.root` the development CA, and the resource attribute `openinference.project.name: governor`, so its spans land in the same Phoenix project. The gateway joins the `telemetry` network. Only requests with a sampled `traceparent` are traced.

```mermaid
flowchart TD
  RUN["governor.workflow (engine)"] --> PH["phase.Collect (engine)"]
  PH --> DISP["POST /phase-runs (engine client, worker server)"]
  PH --> LLM["model.complete (worker LLM span)"]
  PH --> TOOL["add_note (worker tool span)"]
  LLM --> GWL["POST /v1/messages (agentgateway)"]
  GWL --> PROV["POST mock-llm (agentgateway upstream)"]
  TOOL --> GWT["tools/call notes_add_note (agentgateway)"]
```

## Consequences

- In the compose stack every span of a run shares the run span's trace: the engine's run and phase spans, the worker's model and tool spans, and the gateway's spans for the same requests, nested as above. The compose-layer tests check it for both domains (`_check_nesting` in `apps/mrg-cli/tests/compose/test_stack.py`).
- The worker's tool spans keep their run, phase and visit attributes, so filters written for them still match.
- The engine's own HTTP calls (the Docker launcher, the gateway admin API, the engine's MCP session) also get client spans under the run span. They add detail, and some noise, to a trace.
- **Phoenix counts each model call's tokens twice** in its per-trace totals: agentgateway 1.8.1 adds OpenInference token counts (`llm.token_count.*`) to its LLM span at export, and `tracing.remove` does not drop them (it does drop default attributes such as `client.address`; tested). Evaluators read the worker's span, so scores are unaffected. Fixing it needs a gateway release that lets the counts be dropped, or a span filter in a collector.
- Spans are telemetry, not the audit record. A worker can still forge or omit spans; the gateway's access log stays the record of what it did.
