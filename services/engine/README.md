# governor-engine

The engine is mr-governor's control plane: the service that runs a workflow. You submit a run to it (usually with [`mrg`](../../apps/mrg-cli/README.md)), and it walks the run through the domain's lifecycle one phase visit at a time, sending each visit to the agent-worker and deciding where to go next. It also mints the tokens that limit what each visit may do, and writes the run's audit record from the gateway's log.

## Where it fits

The engine is a **service** in its own container (`engine` in the [compose stack](../../infra/compose/README.md)). It hosts the core's `WorkflowEngine` (`governor_core.engine`) behind an HTTPS run API. For each run it prices the models, launches the domain's tool servers, runs the domain's engine policy (preflight), restores a checkpoint when resuming or restarting, and then visits phases by sending each visit's `PhaseSpec` to the agent-worker.

**Trust: trusted.** It is the only long-running container that holds the token signing key (the `engine-keys` volume), the Docker socket (to launch tool servers) and the operator key (which every operator route requires). The one-shot `init` container creates the keys and then exits. The worker never holds any of them.

Who calls it:

- **The operator**, through `mrg`, on the run API. In compose the API is published only on the host's loopback.
- **The agent-worker**, only to renew a phase token (`POST /tokens/refresh`).
- **agentgateway**, to fetch the public keys it verifies tokens with (`/.well-known/jwks.json`) and to stream its access log (`POST /v1/logs`).
- **memory-service**, to fetch the same public keys.

What it calls:

- **agent-worker**, `POST /phase-runs` and its event stream, once per phase visit.
- **agentgateway**: each run's MCP endpoint (`/runs/<run_id>/mcp`) with the run's engine token, the shared `/mcp` endpoint (memory priming and delivery, the catalog listing), and the gateway's admin API (through the launcher, to register tool servers).
- **The Docker Engine API**, through the launcher, to start and stop each run's tool-server containers.
- **guard-service**: `PUT /v1/provenance` and `POST /v1/provenance/release` for each visit's trusted instructions, and `POST /v1/screen` at G6 for the run's outputs.
- **Phoenix**, for traces, when a monitor is configured.

```mermaid
flowchart LR
  mrg["mrg (operator)"] -->|run API, operator key| engine
  engine -->|phase visits| worker[agent-worker]
  engine -->|engine token| gw[agentgateway]
  gw -->|JWKS, access log| engine
  worker -->|token refresh| engine
  engine -->|provenance, G6| guard[guard-service]
  engine -->|launch tool servers| docker[Docker Engine API]
```

For the bigger picture, see the [codebase tour](../../docs/guides/codebase-tour.md) ("Follow one run through the code") and [architecture sections 7.1 and 7.7](../../docs/design/reference-architecture.md#71-identity-and-tool-access-at-the-mcp-gateway). Unfamiliar terms (phase visit, phase token, engine policy, guard point) are in the [glossary](../../README.md#words-you-will-meet).

## Using it

### Run and build

The entrypoint is `python -m governor_engine` (`server.py`): it reads the settings, wires the service in `wiring.py`, and serves it with uvicorn, over HTTPS when `GOVERNOR_TLS` names a certificate. Without `GOVERNOR_DOMAIN` it serves only `/healthz`, so a bare engine needs no Docker daemon or volume.

```sh
# from the repository root
make images PROJECTS=services/engine
scripts/check-image.sh mr-governor/engine:dev
```

The image listens on port 8080 by default (`GOVERNOR_PORT`); the compose stack sets 8443. In practice you run it through the compose stack (`make stack-up`, see [getting started](../../docs/guides/getting-started.md)).

Phase 1 runs one run at a time: a submit while a run is active answers `409`.

### The run API

Every route except four is an **operator route**: it answers only the operator's key as the bearer token (from `GOVERNOR_OPERATOR_KEY_FILE`), and `401` to anyone else, checked before anything else ([record 0030](../../docs/decisions/0030-engine-api-operator-key.md)). The worker can reach this API but holds no operator key, so one run's worker cannot submit, cancel, watch or read another run. The four public routes serve nothing secret or check their own credential. `governor_engine.api.PUBLIC_ROUTES` lists them; a route added without being listed there is an operator route.

| Method and path | Access | What it does |
| --- | --- | --- |
| `GET /healthz` | public | Liveness, for the container's health check |
| `GET /.well-known/jwks.json` | public | The public keys the gateway verifies tokens against, with `Cache-Control: public, max-age=60` |
| `POST /tokens/refresh` | phase token | Renew a phase token, sent as the bearer token. `200` with `{token, expires_at}`; `401` for a missing, unknown or expired token; `403` with a `reason` once the visit has ended, its deadline has passed or its budget is spent ([record 0011](../../docs/decisions/0011-identity-and-token-refresh.md)) |
| `POST /v1/logs` | access-log key | The gateway's access log as an OTLP/HTTP protobuf logs export (at most 8 MiB, `application/x-protobuf`). The bearer key is compared in constant time (`hmac.compare_digest`). Served only when `GOVERNOR_ACCESS_LOG_KEY_FILE` is set |
| `POST /runs` | operator | Submit a run: `run_id` (generated when omitted), `launch_options`, `parameters`, `models` (tier to model id), `resume` (default true), `restart_from`. `201` with the run's view; `409` while a run is active; `422` for an invalid body; `503` with no domain |
| `GET /runs/{run_id}` | operator | Status (`running`, `auditing`, `finished`), and the `RunResult` once finished, with `records_error` when a record could not be written |
| `DELETE /runs/{run_id}` | operator | Cancel. `202`; the run ends with `cancelled` |
| `GET /runs/{run_id}/events` | operator | Server-sent events, one per domain event (the SSE `event` is its `kind`), from the start of the run. `run_finished` comes once the run's records are written |
| `GET /runs/{run_id}/files/{tree}` | operator | The entry names in the run's `records` or `artifacts` tree, read from the run store (for `mrg results`) |
| `GET /runs/{run_id}/files/{tree}/{name}` | operator | One entry's bytes. Checkpoints and the output guard's `withheld/` records are never served. A running run's artifacts, and any the output guard has not cleared, answer `409` |
| `POST /memory/imports` | operator | Import another system's finished runs as memories (for `mrg memory import`, [record 0044](../../docs/decisions/0044-memory-backfill.md)). `409` while a run is active; `503` without a domain, a memory outbox, or a domain memory policy that reads history |
| `GET /catalog/tools` | operator | Every tool the gateway's shared endpoint lists, listed with a short-lived catalog token, for `mrg catalog approve --live`. `502` when the gateway cannot list; `503` without a domain or `GOVERNOR_GATEWAY_MCP_URL` |

The request and response models are `SubmitRequest` and `RunView` in `governor_engine.runs`; the module docstring of `governor_engine.api` lists every status code.

### Settings

`EngineSettings` (`settings.py`) reads `GOVERNOR_*` environment variables. Nested fields use `__` (for example `GOVERNOR_TLS__CERTFILE`), or the whole field as JSON. Adapter selections are JSON of the form `{"adapter": "<name>", "options": {...}}`. Unknown fields are rejected.

**Required once a domain is configured** (the engine refuses to start without them):

| Variable | Meaning |
| --- | --- |
| `GOVERNOR_DOMAIN` | The domain pack (`governor.domain` entry point), for example `{"adapter": "example"}`. Without it only `/healthz` answers |
| `GOVERNOR_WORKER_URL` | The agent-worker's phase-run API |
| `GOVERNOR_OPERATOR_KEY_FILE` | A file holding the operator's key, which every operator route requires |
| `GOVERNOR_OUTPUT_GUARD` | The `governor.guard` adapter that screens each run's outputs at G6 (in compose, `guard-service` from [`guard-remote`](../../adapters/guard-remote/README.md)). A guard port has no off mode |
| `GOVERNOR_TOOL_CATALOG` | The pinned tool catalog that `mrg catalog approve` writes. It must approve the domain's role tools and tool-server images |

**Adapter selections** (see Extension points for the choices): `GOVERNOR_RUN_STORE`, `GOVERNOR_LAUNCHER`, `GOVERNOR_CREDENTIAL_ISSUER`, `GOVERNOR_CALL_LOG`, `GOVERNOR_TOOL_SESSIONS`, `GOVERNOR_MONITOR`.

**Everything else:**

| Variable | Default | Meaning |
| --- | --- | --- |
| `GOVERNOR_HOST`, `GOVERNOR_PORT` | `0.0.0.0`, 8080 | Where the API listens |
| `GOVERNOR_TLS` | unset | `certfile` and `keyfile` to serve HTTPS, and `ca_file`, the CA the engine trusts for its own calls (worker, guard-service) |
| `GOVERNOR_PUBLIC_URL` | unset | The engine as the worker reaches it. Phase specs name its refresh endpoint; without it phase tokens cannot be renewed |
| `GOVERNOR_GATEWAY_MCP_URL` | unset | The gateway's shared MCP endpoint (`/mcp`), where the engine primes each phase from memory-service, delivers memories, and lists tools for the catalog |
| `GOVERNOR_GUARD_SERVICE_URL` | unset | guard-service, where each visit registers its trusted instruction sections. Unset, nothing is registered and guard-service screens every section |
| `GOVERNOR_ACCESS_LOG_KEY_FILE` | unset | The key the gateway's access-log export must carry. With it the engine serves `POST /v1/logs` and appends each tool call to the call log, which must then accept writes (`CallLogWriter`) |
| `GOVERNOR_OUTBOX_PATH` | unset | The memory outbox's SQLite file. With it, facts the domain's memory policy distills wait there until a background publisher delivers them to memory-service, with backoff. Without it the engine primes from memory but writes none. A file that cannot be opened stops start-up |
| `GOVERNOR_MODELS` | `{}` | Model tier to model id, the default binding for every run (a run's request may rebind tiers) |
| `GOVERNOR_MODEL_CATALOG` | the core's | A model catalog file in place of `governor_core.model_catalog`'s default |
| `GOVERNOR_TOKEN_TTL_SECONDS` | 300 | A phase token's lifetime |
| `GOVERNOR_ENGINE_TOKEN_TTL_SECONDS` | 43200 (12 hours) | The engine token's lifetime |
| `GOVERNOR_MAX_ITERATIONS` | 50 | The most phase visits one run may make |
| `GOVERNOR_AUDIT_SETTLE_SECONDS` | 15 | How long the audit waits for the gateway's last access-log batch |
| `GOVERNOR_DECISION_TOKENS` | unset | The decision callers' token files (guard-service's and memory-service's), see below |
| `GOVERNOR_TRANSITION_CHECK` | unset | The advisory transition check, see below |

The compose stack's values are in `infra/compose/compose.yaml` under `engine`, with a comment on each.

### Models and prices

The model catalog is the only price list. Before any paid call the engine refuses a run whose tiers bind a model the catalog cannot price, leave a phase's tier unbound, or whose request binds a tier the lifecycle does not declare. `GOVERNOR_MODELS` may bind tiers that only other domains declare, so one deployment can serve every domain: a domain skips them ([record 0026](../../docs/decisions/0026-leak-review.md)), and a misspelt tier is caught only when it leaves a declared tier unbound. The worker's model adapter must read the same catalog (its `model_catalog` option), or a model priced here is refused there.

### The pinned tool catalog

`GOVERNOR_TOOL_CATALOG` names the file `mrg catalog approve` writes ([record 0022](../../docs/decisions/0022-pinned-tool-catalog.md)). The launcher starts each tool server only from the image digest the catalog approves. Preflight fails a run whose listed tools differ from the catalog in any target, and third-party targets are compared again at the start of every phase visit. The engine reads the file at start (a bad catalog, or one for another domain, stops it) and again at every run's start, so a re-approval takes effect at the next run.

### Preflight and the audit log

Every engine call goes through the gateway with the run's engine token. Preflight lists tools twice: with the engine token, which must see every control-plane tool and every tool the engine policy declares, and with a catalog token (30 seconds, never sent to a worker), which must see every tool an agent role names. A missing tool fails the run before the first visit ([record 0019](../../docs/decisions/0019-worker-engine-audit.md)).

At the end of a run, `AuditRecorder` (`records.py`) writes `audit.jsonl`: the run's events, then the gateway's record of the run's tool calls from the call log (`gateway_call`, `"verified": true`), then any `audit_mismatch` (a call the worker's events omit or invent) and one `audit_reconciliation` summary. Worker events stay `"verified": false`, with `gateway_match` saying whether a gateway record backs them. Job-status polls are counted, not reconciled. The gateway exports in batches, so the recorder reads the call log again while a worker event is unbacked, for up to `GOVERNOR_AUDIT_SETTLE_SECONDS`.

A run is `finished` only once its audit log is written ([record 0031](../../docs/decisions/0031-audit-before-finished.md)). Between the engine's return and that write the run is `auditing`: its view has no result yet and its event stream holds back `run_finished`, so a client that fetches the files when it sees the result, or when the stream ends, finds `audit.jsonl`. A summary, denials or audit log that could not be written is `records_error` on the finished view, and `mrg` exits 1 for it.

A successful model call that the gateway logs with no cost is recorded at $0 with a warning in the engine's log, so a missing entry in the gateway's cost catalog is visible.

### The output guard (G6)

Before a run's `summary.json` is written, the engine screens what it will hand back through `GOVERNOR_OUTPUT_GUARD` (in compose, guard-service's `g6` chain; [record 0038](../../docs/decisions/0038-memory-and-output-guards.md)). The domain declares what is screened (`DomainPack.output_guard()`):

- **The outcome.** Every string in the domain outcome. A redaction replaces it; a block or a failure replaces it with `[withheld by the output guard]`.
- **Artifacts** whose names match the domain's patterns. A redaction rewrites the file; a block, a failure, a file over the size limit or one that is not UTF-8 moves it out of the artifacts tree.

What was replaced or moved is kept under the run's `records/withheld/`, which the API never serves. A run's artifacts are served only once its screen has cleared every one it had to (`records/withheld/cleared.json`, removed as each run starts): a run whose screen could not read, rewrite or move an artifact, or that never ended, answers `409` for its artifacts. The run's result and span carry the counts (`outputs`).

### Decision caller tokens

guard-service asks decision models through the gateway's decisions listener (5443, on the guard network), and memory-service's triage through the memory-decisions listener (6443, on the memory network); both need a token the engine signed. Since only the engine holds signing keys, `GOVERNOR_DECISION_TOKENS` (`decision_tokens.py`) makes the engine mint each caller's token and keep it current in a file on a volume only it and that caller mount. It is a list of callers (a single object is a list of one), each with `path`, `caller` (default `guard-service`; its token's `sub` is `<caller>/decisions`), `models` (the exact model ids allowed), `ttl_seconds` (120) and `rotate_seconds` (20); each caller and each path may appear once. Each file is replaced atomically. On each `up`, the stack's `init` removes a token file older than a minute, which has expired at the live stack's `ttl_seconds` of 60. Unset, no such token is minted, and a client configured with a `token_file` raises `DecisionRequestError` on every call, so it fails closed. The live stack sets it in `infra/compose/live.override.yaml`.

### The advisory transition check

`GOVERNOR_TRANSITION_CHECK` turns on an advisory check after every visit (unset, the engine asks nothing). It asks `transition.justified@v1` and, for a visit entered with a backtrack's directive, `transition.directive-applied@v1`, then flags the phase span (`governor.phase.transition_check*`) and blocks nothing.

- `sources` lists the decision sources in fallback order, each a `name`, an exact `model` and a `client` (a `governor.decisions` adapter selection) pointed at the gateway's LLM listener. The engine adds the model to the adapter's options; it holds no provider key.
- `escalation` is where an uncertain or refused answer goes, a plain client such as the LLM judge.
- `justified` and `directive` may name a domain's question instead, for example `{"question": "data-science.transition-justified@v1", "adverse": "options:unsupported,weak"}`. Set `directive` to `null` to ask only the first.
- `calibration_dir` adds records to the core's. Every source needs a calibration record for its question, or start-up stops.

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

The input text and its layout are in `governor_core.engine.transition_check`. Binding another decision model is configuration only: [`infra/decisions`](../../infra/decisions/README.md) binds `jev-1.14.0` with a deployment catalog (`GOVERNOR_MODEL_CATALOG`, and each client's `model_catalog`) and its own records (`calibration_dir`), as [record 0025](../../docs/decisions/0025-second-decision-binding.md) describes.

## Extension points

The engine is a composition root: `wiring.py` is the only module that names concrete adapters, and each setting below picks one by name. Adapters are found through Python entry points, so installing a package that publishes one in the engine's image makes it selectable. To add one, write an adapter that passes its port's contract suite in [`governor-testkit`](../../packages/governor-testkit/) and register it under the group (see [Part 3 of getting started](../../docs/guides/getting-started.md#part-3-swap-the-parts)).

| Setting | Port (`governor_core.ports`) | Entry point group | Default | Other choices |
| --- | --- | --- | --- | --- |
| `GOVERNOR_DOMAIN` | `DomainPack` | `governor.domain` | none | `example`, `data-science` (both in the image) |
| `GOVERNOR_RUN_STORE` | `RunStore` | `governor.run_store` | `memory` (in-tree) | `fs` ([`runstore-fs`](../../adapters/runstore-fs/)) |
| `GOVERNOR_LAUNCHER` | `ToolServerLauncher` | `governor.tool_server_launcher` | `stub` (in-tree) | `docker` ([`launcher-docker`](../../adapters/launcher-docker/)) |
| `GOVERNOR_CREDENTIAL_ISSUER` | `CredentialIssuer` | `governor.credential_issuer` | `stub` (in-tree) | `local` ([`identity-local`](../../adapters/identity-local/)) |
| `GOVERNOR_CALL_LOG` | `CallLog` | `governor.call_log` | `memory` (in-tree) | `agentgateway` ([`gateway-agentgateway`](../../adapters/gateway-agentgateway/), deduplicated and kept in a file) |
| `GOVERNOR_MONITOR` | `Monitor` | `governor.monitor` | `none` (no-op) | `phoenix` ([`monitor-phoenix`](../../adapters/monitor-phoenix/)) |
| `GOVERNOR_OUTPUT_GUARD` | `Guard` | `governor.guard` | required | `guard-service` ([`guard-remote`](../../adapters/guard-remote/)) |
| `GOVERNOR_TRANSITION_CHECK` sources | `DecisionClient` | `governor.decisions` | unset | `decisions-api`, `llm-judge`, `decisions-keys` |
| `GOVERNOR_TOOL_SESSIONS` | `ToolSessionFactory` (defined in `wiring.py`) | none in the tree | `mcp` (in-tree, MCP streamable HTTP through `governor-runtime`; option `ca_file`) | |

The compose stack selects `fs`, `docker`, `local` (its keys on the `engine-keys` volume), `agentgateway` (in `/call-log/calls.jsonl` on the `call-log` volume), `phoenix` and `guard-service`.

Behaviour that is specific to one kind of work does not belong here: put it in a domain pack (its lifecycle, engine policy, gates, memory policy and output guard). The [getting started guide](../../docs/guides/getting-started.md#part-2-adapt-it-to-your-own-domain) walks through building one.

## Tests

```sh
uv run pytest services/engine
```

- `tests/unit/`: the run API through the real app, the composition root, token refresh, the dispatcher, the audit recorder, the access-log route, the output guard end to end with guard-service in process, the pinned catalog, decision tokens and the transition check's wiring.
- `tests/contract/test_sqlite_outbox.py`: the memory outbox against the testkit's outbox contract suite.
- `tests/live/test_live_transition_check.py`: the transition check on Jev in a real example run, in process. Paid (about five calls) and skipped unless `MRG_TRANSITION_LIVE_URL` names a loopback gateway started as in [`packages/governor-core/calibration/README.md`](../../packages/governor-core/calibration/README.md).

The whole stack, engine included, is exercised by `make stack-test` (see [`apps/mrg-cli`](../../apps/mrg-cli/README.md)).

## Learn more

- [Architecture 7.1](../../docs/design/reference-architecture.md#71-identity-and-tool-access-at-the-mcp-gateway) (identity and tool access) and [7.7](../../docs/design/reference-architecture.md#77-agent-harness-the-reference-runtime-and-pydantic-ai) (the agent harness)
- Decision records: [0011](../../docs/decisions/0011-identity-and-token-refresh.md) (token refresh), [0018](../../docs/decisions/0018-gateway-enforcement.md) (gateway enforcement and the access log), [0019](../../docs/decisions/0019-worker-engine-audit.md) (preflight and audit), [0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md) (the first operator route), [0030](../../docs/decisions/0030-engine-api-operator-key.md) (the operator key), [0031](../../docs/decisions/0031-audit-before-finished.md) (audit before finished), [0038](../../docs/decisions/0038-memory-and-output-guards.md) (G6), [0042](../../docs/decisions/0042-engine-priming-and-outbox.md) (priming and the outbox)
- Related services: [agent-worker](../agent-worker/README.md), [guard-service](../guard-service/README.md), [memory-service](../memory-service/README.md)
