# memory-service

memory-service is mr-governor's learned memory: what earlier runs found out, kept so later runs can use it. It serves two MCP tools, `recall_memory` and `remember`, over a pluggable `MemoryStore`, and it removes personal data from every fact before storing it. The tool contract is mr-governor's own (`governor_core.memory`), so prompts and roles stay the same when the storage backend changes.

## Where it fits

memory-service is a **service** in its own container (`memory-service` in the [compose stack](../../infra/compose/README.md)). It is an MCP server behind agentgateway, and the composition root over the `MemoryStore` port (`governor_core.ports.memory`).

Who calls it, always through agentgateway (which forwards the caller's token to this service only):

- **The agent**, with `recall_memory`, when its phase's role grants `memory/recall_memory`. memory-service joins every run's MCP endpoint as a shared target.
- **The engine**, with `recall_memory` to prime each phase's prompt, and with `remember` to deliver the facts its memory outbox holds. Only the engine may write.

What it calls:

- **The engine**, for the public keys (JWKS) it verifies tokens against.
- **guard-service**, `POST /v1/screen` at G5, for every write.
- **The store's backend**: the filesystem store needs nothing; Mem0 is a server of its own.
- **agentgateway**, when memory triage is on, for its decision sources: in the compose stack, the gateway's memory-decisions listener (6443) on the `memory` network, the only gateway listener memory-service can reach, with a token the engine writes for `memory-service/decisions`. The live stack (`infra/compose/live.override.yaml`) turns triage on, advisory, on Jev; the mock stack does not, since the mock provider serves no decision model.
- **Phoenix**, when a monitor is configured.

**Trust: trusted, and it fails open.** A memory outage costs recall, not the run: a store that cannot start becomes the null store, which recalls nothing and refuses writes, so the engine's outbox keeps every fact and retries. Its guards fail closed, though: **it redacts before storing**, and a redaction guard or G5 classifier that fails refuses the write rather than storing unredacted text. In compose it is on the internal `memory` network (with agentgateway and the engine), `memory-guard` (with guard-service only) and `mem0-store` (with the Mem0 server only), so the worker cannot reach it and it has no route out. `apps/mrg-cli/tests/compose` checks this.

See the [codebase tour](../../docs/guides/codebase-tour.md) and [architecture 7.5](../../docs/design/reference-architecture.md#75-memory-an-mcp-service-that-the-agent-and-the-engine-both-use).

## Using it

### The tools

- `recall_memory(query, kinds?, k?)`: items in the caller's scope, most relevant first (`k` defaults to 5, at most 50), labelled as data from earlier runs.
- `remember(content, kind, evidence?, idempotency_key, source_hash?)`: store one fact. Engine only.

Every call is checked here, whatever the gateway already checked:

1. **The forwarded token.** It is verified against the engine's JWKS (RS256, a `kid` the JWKS publishes, the issuer, the `mcp-gateway` audience, expiry). The JWKS is cached for its `max-age`, with at most one refetch per 10 s for an unknown `kid`. A request to the MCP endpoint without a valid token gets `401` before any MCP handling.
2. **The scope is the token's `mem_scope` claim.** Neither tool takes a scope argument (an unknown argument is refused), and a token without `mem_scope` may neither recall nor write. So one run cannot even name another run's scope.
3. **Writes come from the engine.** The token's `sub` must be `<run_id>/engine`, and the idempotency key must start with `<run_id>/`, so one run cannot replay or shadow another run's writes.
4. **Redaction before storing.** The content and every string in the evidence go through the redaction guard (`guard-presidio`). A guard that fails refuses the write. Evidence keys must be short identifiers.
5. **G5's classifier** ([record 0038](../../docs/decisions/0038-memory-and-output-guards.md)). The redacted content is screened at `g5` by guard-service's chain (through `guard-remote`) for poisoning: text that tries to steer later runs. A block refuses the write (`blocked`, final); a redaction replaces the content and counts in `redactions`; a failure refuses it (`guard_unavailable`), so the outbox retries. The evidence is not sent: Presidio has redacted it, and it is labelled data, not instructions.
6. **Triage** ([record 0023](../../docs/decisions/0023-memory-triage.md)), when `GOVERNOR_TRIAGE` is set. The redacted content is asked `memory.durable-specific@v1` once per write. A clear answer stores the item. An adverse one drops it in `enforce` mode (a successful result with `stored: false`, so the outbox does not retry it), flags it in `advisory` mode (the default: stored, and the result's `triage` says so), and `shadow` stores everything. Uncertain and refused answers escalate to the judge when one is wired, else flag. An enforcing triage that cannot decide refuses the write (`triage_unavailable`), so the outbox retries it. `enforce` needs calibrated records and does not start on the core's provisional ones.
7. **The store answers synchronously.** An unavailable store is an error result (`memory_unavailable`), so the engine's outbox is the only retry loop; this service queues nothing.

Every outcome is a tool result. Error results carry a `refusal_code`: `unauthenticated`, `no_memory_scope`, `forbidden`, `invalid_params`, `blocked`, `guard_unavailable`, `triage_unavailable`, `memory_unavailable`, `unknown_tool`. A write's result carries `id`, `stored`, `redactions` and, with triage, `triage` (`action`, `would_act`, `outcome`, `risk`, `source`, `escalated`).

### Settings

`MemoryServiceSettings` (`settings.py`) reads `GOVERNOR_*` environment variables (nested fields with `__`, or the whole field as JSON).

| Variable | Meaning |
| --- | --- |
| `GOVERNOR_STORE` | Required. The `MemoryStore` adapter, for example `{"adapter": "fs", "options": {"root": "/memory"}}`. Fails open to the null store, which refuses writes |
| `GOVERNOR_MIGRATE_TO` | Optional: a second store memory moves to, for example `{"store": {"adapter": "mem0", "options": {"base_url": "https://mem0:8443", "ca_bundle": "/certs/ca/ca.crt"}}, "read_from": "primary", "copy_retry_seconds": 30}`. See below |
| `GOVERNOR_GUARD` | The redaction guard, `{"adapter": "presidio"}` by default. Fails closed |
| `GOVERNOR_CLASSIFIER` | Required: G5's classifier, for example `{"adapter": "guard-service", "options": {"url": "https://guard-service:8443", "ca_file": ...}}`. Fails closed |
| `GOVERNOR_TOKENS` | Required: `{"jwks_url": "https://engine:8443/.well-known/jwks.json", "issuer": "https://engine:8443", "audience": "mcp-gateway", "ca_file": ...}`. `jwks_url` must be HTTPS; `audience` defaults to `mcp-gateway` |
| `GOVERNOR_TRIAGE` | Memory triage, off if unset: `{"sources": [...], "escalation": ..., "mode": "advisory", "calibration_dir": ...}`. Each source is `{"name", "model", "client": {"adapter": "decisions-api" or "llm-judge", "options": {...}}}`, pointed at a gateway listener that serves the decision routes (no provider key here; `https://agentgateway:6443` in the compose stack, with `token_file` naming the engine-written token) |
| `GOVERNOR_MONITOR` | The span exporter, `{"adapter": "none"}` by default; `phoenix` exports each write's `memory.remember` span and triage's `decision.memory-triage` spans |
| `GOVERNOR_TLS__CERTFILE`, `GOVERNOR_TLS__KEYFILE` | The service certificate. Without them it serves plain HTTP, for tests only |
| `GOVERNOR_HOST`, `GOVERNOR_PORT` | `0.0.0.0` and 8443 |
| `GOVERNOR_MCP_PATH` | The MCP endpoint's path, `/mcp` by default. `/healthz` serves liveness |

The compose stack's values are in `infra/compose/compose.yaml` under `memory-service`.

### Migrating to Mem0

With `GOVERNOR_MIGRATE_TO` set, the store is the core's `CompositeMemoryStore` over `GOVERNOR_STORE` (the primary, the filesystem store in compose) and the new store (Mem0, [record 0029](../../docs/decisions/0029-mem0.md)):

- every write goes to both, and is acknowledged only when both stored it, so a write while Mem0 is down is a `memory_unavailable` error the outbox retries (the primary already has it, and the retry is idempotent in both);
- recall reads `read_from` (the primary by default) and falls back to the other store while that one is down, so memory works with Mem0 stopped;
- once the service has started, it copies every item the primary holds into Mem0 in the background, retrying every `copy_retry_seconds` while a store is down, until the copy completes. Items Mem0 already has are skipped, so the copy can run again after any restart.

If either store does not start (it resolves to the null store), the migration is left out with an error in the log, and the service runs on `GOVERNOR_STORE` alone.

### Run and build

The entrypoint is `python -m governor_memory_service`. From the repository root:

```sh
make images PROJECTS=services/memory-service
scripts/check-image.sh mr-governor/memory-service:dev
```

## Extension points

`wiring.py` is the composition root. It selects:

| Setting | Port | Entry point group | Choices in the image |
| --- | --- | --- | --- |
| `GOVERNOR_STORE`, `GOVERNOR_MIGRATE_TO.store` | `MemoryStore` | `governor.memory` | `fs` ([`memory-fs`](../../adapters/memory-fs/), JSON lines), `mem0` ([`memory-mem0`](../../adapters/memory-mem0/)) |
| `GOVERNOR_GUARD`, `GOVERNOR_CLASSIFIER` | `Guard` | `governor.guard` | `presidio` ([`guard-presidio`](../../adapters/guard-presidio/)), `guard-service` ([`guard-remote`](../../adapters/guard-remote/)) |
| `GOVERNOR_TRIAGE` sources | `DecisionClient` | `governor.decisions` | `decisions-api`, `llm-judge` |
| `GOVERNOR_MONITOR` | `Monitor` | `governor.monitor` | `none`, `phoenix` |

- **Another memory backend** (a vector database, a hosted memory API): implement `MemoryStore`, pass the memory contract suite in [`governor-testkit`](../../packages/governor-testkit/) (`contracts/memory.py`), register it under `governor.memory`, and add it to this project's dependencies so the image carries it. The tools, the scoping and the redaction stay here, so the adapter only stores and searches. To move existing memories onto it, use `GOVERNOR_MIGRATE_TO`.
- **What gets remembered** is the domain's choice, not this service's: a domain pack's memory policy distills facts at the end of a run, and the engine delivers them. See the domain packs and [record 0041](../../docs/decisions/0041-domain-memory-policy.md).

## Tests

```sh
uv run pytest services/memory-service
```

- `tests/unit/`: `test_auth.py` (token checks and the JWKS cache), `test_tools.py` (scoping, engine-only writes, redaction, failures), `test_app.py` (the service over HTTPS with the real store and Presidio, and the composition root), `test_migration.py` (the migration's wiring, the service with Mem0 down, and the background copy), `test_classifier.py` (G5: order, block, redact, failure, and the real path through guard-service's app), `test_triage.py` (triage's modes, drops, fallback, escalation, fail-closed paths, spans and the calibration gate).
- `tests/live/`: paid, on demand, through a loopback agentgateway. `test_live_triage.py` triages new items on a live Jev and Haiku 5.5 (set `MRG_TRIAGE_LIVE_URL`); `test_live_g5.py` measures G5's `guard.injection@v1` link on poisoned and ordinary memories (`MRG_G5_LIVE_URL`).
- The compose layer (`make stack-test`) runs the image with a token the engine's keys sign.

## Learn more

- [Architecture 7.5](../../docs/design/reference-architecture.md#75-memory-an-mcp-service-that-the-agent-and-the-engine-both-use), memory
- Decision records: [0023](../../docs/decisions/0023-memory-triage.md) (triage), [0029](../../docs/decisions/0029-mem0.md) (Mem0), [0038](../../docs/decisions/0038-memory-and-output-guards.md) (G5), [0040](../../docs/decisions/0040-memory-service.md) (memory-service), [0041](../../docs/decisions/0041-domain-memory-policy.md) (domain memory policy), [0042](../../docs/decisions/0042-engine-priming-and-outbox.md) (engine priming and the outbox), [0043](../../docs/decisions/0043-agent-recall.md) (agent recall), [0044](../../docs/decisions/0044-memory-backfill.md) (importing history)
- Related: [the engine](../engine/README.md), which writes through its outbox, and [guard-service](../guard-service/README.md), which runs G5
