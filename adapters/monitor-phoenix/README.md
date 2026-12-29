# governor-monitor-phoenix

The `Monitor` port's Phoenix adapter (architecture section 6, plan 1.6), ported from GOVERNOR's `monitoring/phoenix.py`. It exports OpenInference spans over OTLP/HTTP(S) to [Arize Phoenix](https://arize.com/docs/phoenix), from a private OpenTelemetry tracer provider.

Select it in a service's settings:

```
GOVERNOR_MONITOR='{"adapter": "phoenix", "options": {"endpoint": "https://phoenix:6006/v1/traces", "ca_file": "/certs/ca.crt", "capture_content": "full"}}'
```

Options (`PhoenixOptions`): `endpoint`, `ca_file` (the CA that signed Phoenix's certificate), `project_name` (default `governor`), `capture_content` (`off`, `truncated` or `full`; judges need `full`), `max_content_chars` and `export_timeout_seconds`. A bad option stops the service; any other start failure (a missing CA file, say) falls back to the null monitor, because observability fails open.

Modules:

- `monitor`: `PhoenixMonitor`, mapping span kinds to OpenInference (`run` is `CHAIN`, `phase` is `AGENT`, `llm`, `tool` and `decision` keep their names), model calls to `llm.*` attributes and the run id to `session.id`. `inject` writes the current span's W3C `traceparent`, and `attach` continues one. Trace propagation (plan 3.4, decision record 0039): `trace_asgi` wraps an ASGI app in OpenTelemetry's server middleware, and `from_options` instruments every `httpx2` client in the process against the monitor's own provider (`trace_http`, on by default), so each request carries `traceparent`.
- `content`: the content policy every payload goes through.
- `evals`: the schema of a domain pack's Phoenix eval definitions, and a model of what Phoenix shows an evaluator (span view, filter language, code-evaluator call), so a pack can test its definitions against the spans this adapter exports.

The span names and attributes themselves are the core's span contract (`governor_core.telemetry`).
