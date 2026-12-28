# governor-agent-worker

The agent-worker (architecture 7.7, plan 1.5): an HTTPS service that runs one phase visit per request with the reference runtime. It is stateless between visits and holds no provider key and no signing key; its only credential is each visit's phase token, which it never logs.

API (wire models in `governor_core.phase_runs`):

- `POST /phase-runs`, body `PhaseSpec.to_wire()`: starts the visit, answers 201 with `PhaseRunAccepted`.
- `GET /phase-runs/{id}/events`: server-sent events (`tool_called`, then one of `phase_run_ended`, `phase_run_failed`, `phase_run_cancelled`).
- `GET /phase-runs/{id}`: `PhaseRunStatus`. `DELETE /phase-runs/{id}` cancels.
- `GET /healthz`.

Each visit runs the core's generic gates (`governor_core.gates`), exiting with the phase's budget-exhausted trigger, then the domain pack's `phase_gates()`. At startup the worker refuses a runtime that cannot honour the gates.

Settings (`GOVERNOR_` variables): `GOVERNOR_MODEL` (an adapter selection; the image defaults it to the Anthropic adapter at `https://agentgateway:8443`), `GOVERNOR_DOMAIN`, `GOVERNOR_TLS__CERTFILE` and `GOVERNOR_TLS__KEYFILE` (HTTPS; without them it serves plain HTTP, for tests only), `GOVERNOR_GATEWAY_CA_BUNDLE`, `GOVERNOR_ENGINE_CA_BUNDLE` (for the engine's refresh endpoint; the gateway's bundle if unset), `GOVERNOR_PORT`, `GOVERNOR_MAX_TOKENS`.

When a visit's spec names a `refresh_url`, the worker renews the phase token through the engine once half its lifetime has passed (`governor_runtime.token_refresh.RefreshingBearer`), and stops asking once the engine refuses (decision record 0011). Whether a token is renewed is the engine's decision, not the worker's.

Build and check the image from the repository root:

```sh
make images PROJECTS=services/agent-worker
scripts/check-image.sh mr-governor/agent-worker:dev
```
