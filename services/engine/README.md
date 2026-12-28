# governor-engine

The engine service (architecture 7.1 and 7.7, plan 1.4). It hosts the
`WorkflowEngine` from `governor_core.engine`: for each run it prices the
models, launches the domain's tool servers, runs the domain's engine
policy, restores a checkpoint when resuming or restarting, and then visits
phases by sending each visit's `PhaseSpec` to the agent-worker.

## Run API

| Method and path | What it does |
| --- | --- |
| `GET /healthz` | Liveness, for the container's health check |
| `POST /runs` | Submit a run: `run_id`, `launch_options`, `models` (tier to model id), `resume` (default true), `restart_from`. `201`, or `409` while a run is active |
| `GET /runs/{run_id}` | Status, and the `RunResult` once finished |
| `DELETE /runs/{run_id}` | Cancel. `202`; the run ends with `cancelled` |
| `GET /runs/{run_id}/events` | Server-sent events, one per domain event, from the start of the run |
| `GET /runs/{run_id}/files/{tree}` | The entry names in the run's `records` or `artifacts` tree, read from the run store (for `mrg results`) |
| `GET /runs/{run_id}/files/{tree}/{name}` | One entry's bytes. Checkpoints are never served |
| `GET /.well-known/jwks.json` | The public keys the gateway verifies tokens against, with `Cache-Control: public, max-age=60` (plan 2.1) |
| `POST /tokens/refresh` | Renew a phase token, sent as the bearer token: `200` with `{token, expires_at}`; `401` for a missing, unknown or expired token; `403` with a `reason` once the visit has ended or its budget is spent (decision record 0011) |

Phase 1 runs one run at a time. The API is served over HTTPS when
`GOVERNOR_TLS` names a certificate and key. It does not authenticate its
callers yet: in compose it is published only on the host's loopback.

## Configuration

`EngineSettings` (`GOVERNOR_*` variables) selects the adapters:
`GOVERNOR_DOMAIN` (the domain pack; without one only `/healthz` answers),
`GOVERNOR_RUN_STORE`, `GOVERNOR_LAUNCHER`, `GOVERNOR_CREDENTIAL_ISSUER`,
`GOVERNOR_CALL_LOG`, `GOVERNOR_TOOL_SESSIONS` and `GOVERNOR_MONITOR`. The
defaults are the in-tree stand-ins: an in-memory run store, the stub
launcher and issuer, and an empty in-memory call log (the only one until
2.4); the compose stack (`infra/compose`) selects `fs`, `docker`, `local`
(`identity-local`, its keys on the `engine-keys` volume) and `phoenix`, and
the image ships both in-tree domain packs. `GOVERNOR_PUBLIC_URL` is the
engine as the worker reaches it, so phase specs can name the refresh
endpoint; `GOVERNOR_TOKEN_TTL_SECONDS` (300) is a phase token's lifetime and
`GOVERNOR_ENGINE_TOKEN_TTL_SECONDS` (12 hours) the engine token's. Tool sessions use MCP streamable HTTP
(`governor-runtime`'s adapter; option `ca_file` for a private CA). `GOVERNOR_WORKER_URL` is the agent-worker's phase-run API and
`GOVERNOR_GATEWAY_MCP_URL` the gateway's MCP endpoint. `GOVERNOR_IMAGES`
maps each tool server to its image and `GOVERNOR_MODELS` binds tiers to model
ids (a run's request may rebind them). The model catalog
(`governor_core.model_catalog`) is the only price list: the core's default,
or the file `GOVERNOR_MODEL_CATALOG` names. Before any paid call the engine
refuses a run whose tiers bind a model the catalog cannot price, leave a
phase's tier unbound, or bind a tier the lifecycle does not declare. The
worker's model adapter must read the same catalog (its `model_catalog`
option).

`GOVERNOR_ACCESS_LOG_KEY_FILE` names a file holding the key the gateway sends
with its access log. With it, the run API also serves `POST /v1/logs`
(OTLP/HTTP, protobuf, a bearer key compared in constant time, at most 8 MiB):
each `tools/call` entry becomes a record in the call log, which must accept
writes (`CallLogWriter`), so the refresh check counts what the gateway saw
(plan 2.3, [record 0018](../../docs/decisions/0018-gateway-enforcement.md)).
Without it, the route does not exist.

## Build and check

```sh
make images PROJECTS=services/engine
scripts/check-image.sh mr-governor/engine:dev
```
