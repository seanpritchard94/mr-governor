# governor-monitor-phoenix

Sends mr-governor's traces to [Arize Phoenix](https://arize.com/docs/phoenix). It exports OpenInference spans over OTLP/HTTP(S), carries the trace context across every HTTP hop so one run's spans nest under one trace, and reads labelled decision spans back from Phoenix to calibrate decision models.

## Where it fits

This is an adapter: it implements the `Monitor` port (`governor_core.ports.monitor`), and also the core's `AsgiTracing` protocol, so a service can trace its own HTTP server. Any service can load it. The compose stack selects it in the **engine**, the **agent-worker** and **guard-service**; memory-service supports it too. It sends spans to the `infra/phoenix` container.

The callers never use it directly: the engine and worker open spans through the port, and the core's `Monitoring` decorator wraps tool sessions and model clients so each call gets a span. The span names and attributes are the core's span contract (`governor_core.telemetry`). This adapter translates them to what Phoenix understands.

Observability fails open: if Phoenix is down or the adapter cannot start, the run carries on with the core's null monitor. See [architecture section 7.4](../../docs/design/reference-architecture.md#74-llm-gateway-model-switching-and-observability) and the [codebase tour](../../docs/guides/codebase-tour.md).

## Using it

Entry point: group `governor.monitor`, name `phoenix` (`governor_monitor_phoenix.loader:load`). The loader imports OpenTelemetry only when the adapter is selected.

Every service selects its monitor with `GOVERNOR_MONITOR` (the default is `none`, the null monitor). The compose stack sets:

```
GOVERNOR_MONITOR='{"adapter": "phoenix", "options": {"endpoint": "https://phoenix:6006/v1/traces", "ca_file": "/certs/ca/ca.crt"}}'
```

Options (`PhoenixOptions`):

| Option | Default | Meaning |
|---|---|---|
| `endpoint` | `http://localhost:6006/v1/traces` | Phoenix's OTLP/HTTP traces URL. Only OTLP over HTTP is supported, not gRPC. |
| `ca_file` | system store | The CA that signed Phoenix's certificate. |
| `project_name` | `governor` | The Phoenix project the spans go to. |
| `capture_content` | `truncated` | How much prompt and tool content spans keep: `off`, `truncated` (only the newest messages, cut at `max_content_chars`) or `full`. LLM judges need `full`. |
| `max_content_chars` | `2000` | The cut-off for `truncated`. |
| `export_timeout_seconds` | `10` | The exporter's timeout. |
| `trace_http` | `true` | Instrument every `httpx2` client in the process so each request carries `traceparent`. |

A bad option stops the service. Any other start failure (a missing CA file, say) falls back to the null monitor with a warning.

All configuration comes from these options. Nothing is read from `PHOENIX_*` environment variables, and the tracer provider is private to the monitor: it is never made the global OpenTelemetry provider.

### Modules

- **`monitor`**: `PhoenixMonitor`. It maps span kinds to OpenInference (`KIND_MAP`: `run` is `CHAIN`, `phase` is `AGENT`, `guard` is `GUARDRAIL`, and `llm`, `tool` and `decision` keep their names), model calls to `llm.*` attributes, and the run id to `session.id`. Trace propagation: `inject` writes the current span's W3C `traceparent`, `attach` continues one, and `trace_asgi` wraps an ASGI app in OpenTelemetry's server middleware. Health checks (`/healthz`) are not traced.
- **`content`**: `ContentPolicy`, the one place that decides how much content survives into a span.
- **`evals`**: the schema of a domain pack's Phoenix eval definitions (`EvalManifest`, `load_manifest`), and a model of what Phoenix shows an evaluator (`span_view`, the span filter language in `matches`, `run_code_evaluator`), so a pack can test its definitions against the spans this adapter really exports.
- **`calibration`**: `PhoenixCalibrationStore`, which reads a decision use's `DECISION` spans and the labels people put on them through Phoenix's REST API, and publishes them as a Phoenix dataset. `mrg decisions calibrate --phoenix ...` (in `apps/mrg-cli`) uses it to fit a calibration record.

## Extension points

It implements `Monitor` (`span`, `inject`, `attach`, `shutdown`) and `AsgiTracing` (`trace_asgi`), and passes `MonitorContract` from `governor_testkit.contracts.monitor`.

- **Another backend.** Write a sibling adapter (for example `adapters/monitor-<vendor>`) that maps the core's span contract to that backend, never raises into the caller, passes `MonitorContract`, and publishes a loader under `governor.monitor`. Implement `trace_asgi` too if it should trace servers; without it, services are served unwrapped.
- **Domain evaluations.** A domain pack ships its Phoenix evaluators as data (see `domains/example/evals` and `domains/data-science/evals`) and tests them against this adapter's spans with the `evals` module (see each pack's `tests/contract/test_phoenix_evals.py`).
- **New span attributes.** Add them to the core's span contract (`governor_core.telemetry`), not here. A domain's run-span attributes come from its pack.

## Tests

```
uv run pytest adapters/monitor-phoenix
```

- `tests/contract/` runs `MonitorContract`.
- `tests/unit/` covers the span mapping and content policy (`test_monitor.py`), the core's span contract from the engine's hooks to the exported span, and discovery through the entry point (`test_span_contract.py`), trace propagation (`test_propagation.py`: attach, ASGI server spans, `httpx2` client spans) and the calibration store against Phoenix's REST shapes (`test_calibration.py`).

## Learn more

- [Decision record 0039](../../docs/decisions/0039-trace-propagation.md): trace propagation.
- [Decision record 0035](../../docs/decisions/0035-decision-policies-and-calibration.md): decision policies and calibration.
- [`infra/phoenix`](../../infra/phoenix/): the Phoenix container.
