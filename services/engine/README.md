# governor-engine

The engine service (architecture 7.1 and 7.7, plan 1.4). It hosts the
`WorkflowEngine` from `governor_core.engine`: for each run it prices the
models, launches the domain's tool servers, runs the domain's engine
policy, restores a checkpoint when resuming or restarting, and then visits
phases by sending each visit's `PhaseSpec` to the agent-worker.

## Run API

Every route but `/healthz`, the JWKS, `POST /tokens/refresh` and `POST /v1/logs` is an
operator route: it answers only the operator's key as the bearer token
(`GOVERNOR_OPERATOR_KEY_FILE`, which a configured domain requires), and `401` to
anyone else, checked before anything else ([record 0030](../../docs/decisions/0030-engine-api-operator-key.md)).
The worker reaches this API for token refresh and holds no operator key, so one
run's worker cannot submit, cancel, watch or read another run. The four public
routes serve nothing secret or check their own credential (the phase token, the
access-log key); `governor_engine.api.PUBLIC_ROUTES` lists them, and a route added
without being listed there is an operator route.

| Method and path | What it does |
| --- | --- |
| `GET /healthz` | Liveness, for the container's health check |
| `POST /runs` | Submit a run: `run_id`, `launch_options`, `models` (tier to model id), `resume` (default true), `restart_from`. `201`, or `409` while a run is active |
| `GET /runs/{run_id}` | Status (`running`, `auditing`, `finished`), and the `RunResult` once finished, with `records_error` when a record could not be written |
| `DELETE /runs/{run_id}` | Cancel. `202`; the run ends with `cancelled` |
| `GET /runs/{run_id}/events` | Server-sent events, one per domain event, from the start of the run; `run_finished` comes once the run's records are written |
| `GET /runs/{run_id}/files/{tree}` | The entry names in the run's `records` or `artifacts` tree, read from the run store (for `mrg results`) |
| `GET /runs/{run_id}/files/{tree}/{name}` | One entry's bytes. Checkpoints and the output guard's `withheld/` records are never served; a running run's artifacts, and any the output guard has not cleared, answer `409` |
| `GET /.well-known/jwks.json` | The public keys the gateway verifies tokens against, with `Cache-Control: public, max-age=60` (plan 2.1) |
| `POST /tokens/refresh` | Renew a phase token, sent as the bearer token: `200` with `{token, expires_at}`; `401` for a missing, unknown or expired token; `403` with a `reason` once the visit has ended or its budget is spent (decision record 0011) |

Phase 1 runs one run at a time. The API is served over HTTPS when
`GOVERNOR_TLS` names a certificate and key. In compose it is published only on
the host's loopback.

## Configuration

`EngineSettings` (`GOVERNOR_*` variables) selects the adapters:
`GOVERNOR_DOMAIN` (the domain pack; without one only `/healthz` answers),
`GOVERNOR_RUN_STORE`, `GOVERNOR_LAUNCHER`, `GOVERNOR_CREDENTIAL_ISSUER`,
`GOVERNOR_CALL_LOG`, `GOVERNOR_TOOL_SESSIONS`, `GOVERNOR_OUTPUT_GUARD` and `GOVERNOR_MONITOR`. The
defaults are the in-tree stand-ins: an in-memory run store, the stub
launcher and issuer, and an in-memory call log; the compose stack
(`infra/compose`) selects `fs`, `docker`, `local` (`identity-local`, its
keys on the `engine-keys` volume), `agentgateway` for the call log (plan
2.4: deduplicated and kept in `/call-log/calls.jsonl` on the `call-log`
volume) and `phoenix`, and
the image ships both in-tree domain packs. `GOVERNOR_PUBLIC_URL` is the
engine as the worker reaches it, so phase specs can name the refresh
endpoint; `GOVERNOR_TOKEN_TTL_SECONDS` (300) is a phase token's lifetime and
`GOVERNOR_ENGINE_TOKEN_TTL_SECONDS` (12 hours) the engine token's. Tool sessions use MCP streamable HTTP
(`governor-runtime`'s adapter; option `ca_file` for a private CA). `GOVERNOR_WORKER_URL` is the agent-worker's phase-run API and
`GOVERNOR_GATEWAY_MCP_URL` the gateway's shared MCP endpoint (`/mcp`), where
the engine primes each phase from memory-service and delivers memories.
`GOVERNOR_OUTBOX_PATH` names the SQLite file of the memory outbox (plan 4.3,
decision record 0024, engine priming): distilled facts wait there until a
background publisher has delivered them, with backoff; without it the engine
primes but writes no memories, and a file that cannot be opened stops the
engine at start-up.
`GOVERNOR_TOOL_CATALOG` names the pinned tool catalog that `mrg catalog
approve` writes (plan 6.6): the launcher starts each tool server only from
the image digest it approves, preflight fails a run whose listed tools differ
from it in any target, and the third-party targets are compared again at the
start of every phase visit. The engine reads it at start and at every run's
start; a configured domain needs it, and the engine refuses to start on one
that does not approve the domain's role tools and tool-server images.
`GET /catalog/tools` lists the shared endpoint with a catalog token, for
approval (503 without `GOVERNOR_GATEWAY_MCP_URL`). Like every operator route it
answers only the operator's key; it was the first (record 0028), since
guard-service leaves catalog-token listings to the engine. `GOVERNOR_MODELS` binds tiers to model
ids (a run's request may rebind them). The model catalog
(`governor_core.model_catalog`) is the only price list: the core's default,
or the file `GOVERNOR_MODEL_CATALOG` names. Before any paid call the engine
refuses a run whose tiers bind a model the catalog cannot price, leave a
phase's tier unbound, or whose request binds a tier the lifecycle does not
declare. `GOVERNOR_MODELS` may bind tiers only other domains declare, so one
deployment serves every domain: a domain skips them (decision record 0026),
and a misspelt one is caught only when it leaves a declared tier unbound. The
worker's model adapter must read the same catalog (its `model_catalog`
option).

`GOVERNOR_TRANSITION_CHECK` turns on the advisory transition check (plan
5.5; unset, the engine asks nothing after a visit). After every visit the
engine asks `transition.justified@v1` and, for a visit entered with a
backtrack's directive, `transition.directive-applied@v1`, then flags the phase
span (`governor.phase.transition_check*`) and blocks nothing. `sources` lists
the decision sources in fallback order, each a name, an exact model and a
`governor.decisions` adapter selection pointed at the gateway's LLM listener
(the engine adds the model to the adapter's options; it holds no provider
key); `escalation` is where an uncertain or refused answer goes, a plain
client such as the LLM judge. `justified` and `directive` may name a domain's
question instead (for example `data-science.transition-justified@v1` with
`adverse: options:unsupported,weak`), and `calibration_dir` adds records to
the core's; every source needs a record for its question, or start-up stops.
The input text and its layout are in `governor_core.engine.transition_check`.

Binding another decision model is configuration only: [`infra/decisions`](../../infra/decisions/README.md) binds `jev-1.14.0` with a deployment catalog (`GOVERNOR_MODEL_CATALOG`, and each client's `model_catalog`) and its own records (`calibration_dir`), as plan 5.7 asks (decision record 0025).

```json
{"sources": [
   {"name": "decisions-api", "model": "jev-1.16.0",
    "client": {"adapter": "decisions-api", "options": {"base_url": "https://agentgateway:4443"}}},
   {"name": "llm-judge", "model": "claude-haiku-5-5",
    "client": {"adapter": "llm-judge", "options": {"client": {"adapter": "anthropic",
      "options": {"base_url": "https://agentgateway:4443"}}}}}],
 "escalation": {"name": "llm-judge", "model": "claude-haiku-5-5",
   "client": {"adapter": "llm-judge", "options": {"client": {"adapter": "anthropic",
     "options": {"base_url": "https://agentgateway:4443"}}}}}}
```

`tests/live/test_live_transition_check.py` runs it on Jev in a real example
run in process (paid, about five calls; skipped unless
`MRG_TRANSITION_LIVE_URL` names a loopback gateway started as in
`packages/governor-core/calibration/README.md`).

## The output guard (G6)

Before a run's `summary.json` is written, the engine screens what it will
hand back (plan 6.5, [decision record 0028](../../docs/decisions/0028-memory-and-output-guards.md)),
through `GOVERNOR_OUTPUT_GUARD` (guard-service's `g6` chain, through
`guard-remote`). The domain declares what is screened (`DomainPack.output_guard()`):

- **The outcome.** Every string in the domain outcome. A redaction replaces
  it; a block or a failure replaces it with `[withheld by the output guard]`.
- **Artifacts** whose names match the domain's patterns. A redaction
  rewrites the file; a block, a failure, a file over the size limit or one
  that is not UTF-8 moves it out of the artifacts tree.

What was replaced or moved is kept under the run's `records/withheld/`,
which the API never serves. A run's artifacts are served only once its
screen has cleared every one it had to (`records/withheld/cleared.json`,
removed as each run starts): a run whose screen could not read, rewrite or
move an artifact, or that never ended, answers `409` for its artifacts. The run's result and span carry the counts
(`outputs`). `GOVERNOR_OUTPUT_GUARD` is required with a domain: the
engine does not start without it, since a guard port has no off mode.
`GOVERNOR_ACCESS_LOG_KEY_FILE` names a file holding the key the gateway sends
with its access log. With it, the run API also serves `POST /v1/logs`
(OTLP/HTTP, protobuf, a bearer key compared in constant time, at most 8 MiB):
each `tools/call` entry becomes a record in the call log, which must accept
writes (`CallLogWriter`), so the refresh check counts what the gateway saw
(plan 2.3, [record 0018](../../docs/decisions/0018-gateway-enforcement.md)).
Without it, the route does not exist.

## Preflight and the audit log (plan 2.4)

Every engine call goes through the gateway with the run's engine token.
Preflight lists tools twice: with the engine token, which must see every
control-plane tool and every tool the engine policy declares, and with a
catalog token (30 seconds, never sent to a worker), which must see every
tool an agent role names. A missing tool fails the run before the first
visit ([record 0019](../../docs/decisions/0019-worker-engine-audit.md)).

At the end of a run, `AuditRecorder` writes `audit.jsonl` with the run's
events, then the gateway's record of the run's tool calls from the call log
(`gateway_call`, `"verified": true`), then any `audit_mismatch` (a call the
worker's events omit or invent) and one `audit_reconciliation` summary.
Worker events stay `"verified": false`, with `gateway_match` saying whether a
gateway record backs them. Job-status polls are counted, not reconciled. The
gateway exports in batches, so the recorder reads the call log again while a
worker event is unbacked, for up to `GOVERNOR_AUDIT_SETTLE_SECONDS` (15).

A run is `finished` only once its audit log is written ([record
0031](../../docs/decisions/0031-audit-before-finished.md)). Between the
engine's return and that write the run is `auditing`: its view has no result
yet and its event stream holds back `run_finished`, so a client that fetches
the files when it sees the result, or when the stream ends, finds
`audit.jsonl`. A summary, denials or audit log that could not be written is
`records_error` on the finished view, and `mrg` exits 1 for it.

## Build and check

```sh
make images PROJECTS=services/engine
scripts/check-image.sh mr-governor/engine:dev
```
