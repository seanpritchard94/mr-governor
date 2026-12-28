# governor-agent-worker

The agent-worker (architecture 7.7, plan 1.5): an HTTPS service that runs one phase visit per request with the runtime `GOVERNOR_RUNTIME` selects: the reference runtime (default) or the Pydantic AI runtime (`adapters/runtime-pydantic-ai`, plan 7.2). It is stateless between visits and holds no provider key and no signing key; its only credential is each visit's phase token, which it never logs.

API (wire models in `governor_core.phase_runs`):

- `POST /phase-runs`, body `PhaseSpec.to_wire()`: starts the visit, answers 201 with `PhaseRunAccepted`.
- `GET /phase-runs/{id}/events`: server-sent events (`tool_called`, then one of `phase_run_ended`, `phase_run_failed`, `phase_run_cancelled`).
- `GET /phase-runs/{id}`: `PhaseRunStatus`. `DELETE /phase-runs/{id}` cancels.
- `GET /healthz`.

Each visit runs the core's generic gates (`governor_core.gates`), exiting with the phase's budget-exhausted trigger, then the domain pack's `phase_gates()`. At startup the worker builds the selected runtime once and refuses to serve if the capabilities it declares (`AgentRuntime.capabilities`) cannot honour the core's and the domain's gates (`check_runtime_supports`), so a mismatch never reaches a paid run.

Settings (`GOVERNOR_` variables): `GOVERNOR_RUNTIME` (`{"kind": "reference"}` by default, or `{"kind": "pydantic-ai", "llm_url": ..., "llm_ca_bundle": ..., "model_catalog": ...}`), `GOVERNOR_MODEL` (the reference runtime's model, an adapter selection; the image defaults it to the Anthropic adapter at `https://agentgateway:8443`; the Pydantic AI runtime ignores it, with a warning), `GOVERNOR_MODEL_RESILIENCE__*` (timeout and breaker, applied to either runtime's model calls), `GOVERNOR_DOMAIN`, `GOVERNOR_TLS__CERTFILE` and `GOVERNOR_TLS__KEYFILE` (HTTPS; without them it serves plain HTTP, for tests only), `GOVERNOR_GATEWAY_CA_BUNDLE`, `GOVERNOR_ENGINE_CA_BUNDLE` (for the engine's refresh endpoint; the gateway's bundle if unset), `GOVERNOR_PORT`, `GOVERNOR_MAX_TOKENS`.

The image sets `PYDANTIC_AI_NO_VERSION_CHECK=1`, so Pydantic AI never calls `info.pydantic.dev`.

When a visit's spec names a `refresh_url`, the worker renews the phase token through the engine once half its lifetime has passed (`governor_runtime.token_refresh.RefreshingBearer`), and stops asking once the engine refuses (decision record 0011). Whether a token is renewed is the engine's decision, not the worker's.

Build and check the image from the repository root:

```sh
make images PROJECTS=services/agent-worker
scripts/check-image.sh mr-governor/agent-worker:dev
```
