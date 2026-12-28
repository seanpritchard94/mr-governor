# governor-guard-remote

A `Guard` adapter that asks guard-service for a verdict over HTTPS (architecture 7.6, plan 6.5). Entry point `governor.guard: guard-service`.

memory-service selects it as G5's classifier, which runs after its own Presidio redaction, and the engine as G6, the domain's output guard. Each `check` is one `POST /v1/screen` (`governor_core.guard_screen`) with one item at the input's guard point; guard-service runs that point's chain and answers with the verdict it acted on, so a shadow link never blocks or redacts.

```json
{"adapter": "guard-service", "options": {"url": "https://guard-service:8443", "ca_file": "/certs/ca/ca.crt"}}
```

- `url` must be HTTPS: every hop between containers is.
- `timeout_seconds` (10) bounds one check; guard-service's own request budget is shorter, so it normally answers first.
- **Fails closed.** A transport error, a status other than 200, an answer that does not parse, or a check at a point the API does not serve (only G5 and G6) raises `GuardServiceUnavailableError`, which a chain or caller turns into a refusal. Nothing is retried here.
- Only the engine, the gateway and memory-service share a network with guard-service in the compose stack, so the worker cannot ask it anything.
