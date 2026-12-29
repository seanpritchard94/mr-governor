# memory-service

The MCP facade over a `MemoryStore` (architecture 7.5, plan 4.1). It serves two tools, the contract mr-governor defines (`governor_core.memory`), over HTTPS behind agentgateway:

- `recall_memory(query, kinds?, k?)`: items in the caller's scope, most relevant first, labelled as data from earlier runs.
- `remember(content, kind, evidence?, idempotency_key, source_hash?)`: store one fact. Engine only.

Every call is checked here, whatever the gateway checked:

1. **The forwarded token.** The gateway forwards the caller's token to memory-service only. It is verified against the engine's JWKS (RS256, `kid`, issuer, the `mcp-gateway` audience, expiry), and the JWKS is cached for its `max-age` with at most one refetch per 10 s for an unknown `kid`. A request to the MCP endpoint without a valid token gets `401` before any MCP handling.
2. **The scope is the token's `mem_scope`.** Neither tool takes a scope (an unknown argument is refused), and a token without `mem_scope` may neither recall nor write.
3. **Writes come from the engine**: the token's `sub` must be `<run_id>/engine`, and the idempotency key must start with `<run_id>/`.
4. **Redaction before storing.** The content and every string in the evidence go through the guard (`guard-presidio`); a guard that fails refuses the write. Evidence keys must be short identifiers.
5. **G5's classifier (plan 6.5, [record 0038](../../docs/decisions/0038-memory-and-output-guards.md)).** When `GOVERNOR_CLASSIFIER` is set, the redacted content is screened at `g5` by guard-service's chain (through `guard-remote`), before triage. A block refuses the write (`blocked`, terminal); a redaction replaces the content and counts in `redactions`; a failure refuses it (`guard_unavailable`), so the outbox retries. The evidence is not sent: Presidio has redacted it, and it is labelled data, not instructions.
6. **Triage after redaction (plan 5.6, [record 0023](../../docs/decisions/0023-memory-triage.md)).** When `GOVERNOR_TRIAGE` is set, the redacted content is asked `memory.durable-specific@v1` once per write. A clear answer stores the item; an adverse one drops it in `enforce` mode (a successful result with `stored: false`, so the outbox does not retry it) and flags it in `advisory` mode (the default: stored, and the result's `triage` says so); `shadow` stores everything. Uncertain and refused answers escalate to the judge when one is wired, else flag. An enforcing triage that cannot decide refuses the write (`triage_unavailable`), so the outbox retries it; `enforce` needs calibrated records and does not start on the core's provisional ones.
7. **The store answers synchronously**, and an unavailable store is an error result (`memory_unavailable`), so the engine's outbox is the only retry loop.

Error results carry a `refusal_code`: `unauthenticated`, `no_memory_scope`, `forbidden`, `invalid_params`, `blocked`, `guard_unavailable`, `triage_unavailable`, `memory_unavailable`, `unknown_tool`. A write's result carries `id`, `stored`, `redactions` and, with triage, `triage` (`action`, `would_act`, `outcome`, `risk`, `source`, `escalated`).

## Configuration (`GOVERNOR_` variables)

| Variable | Meaning |
|----------|---------|
| `GOVERNOR_STORE` | The `MemoryStore` adapter, for example `{"adapter": "fs", "options": {"root": "/memory"}}`. Fails open to the null store, which refuses writes. |
| `GOVERNOR_MIGRATE_TO` | Optional: a second store memory moves to (4.5), for example `{"store": {"adapter": "mem0", "options": {"base_url": "https://mem0:8443", "ca_bundle": "/certs/ca/ca.crt"}}, "read_from": "primary", "copy_retry_seconds": 30}`. See below. |
| `GOVERNOR_GUARD` | The redaction guard, `{"adapter": "presidio"}` by default. Fails closed. |
| `GOVERNOR_TOKENS` | `{"jwks_url": "https://engine:8443/.well-known/jwks.json", "issuer": "https://engine:8443", "audience": "mcp-gateway", "ca_file": ...}` |
| `GOVERNOR_CLASSIFIER` | G5's classifier, required (the service does not start without it): `{"adapter": "guard-service", "options": {"url": "https://guard-service:8443", "ca_file": ...}}`. Fails closed. |
| `GOVERNOR_TRIAGE` | Memory triage, off if unset: `{"sources": [...], "escalation": ..., "mode": "advisory", "calibration_dir": ...}`. Each source is `{"name", "model", "client": {"adapter": "decisions-api" or "llm-judge", "options": {...}}}`, pointed at the gateway's LLM listener (no provider key here). |
| `GOVERNOR_MONITOR` | The span exporter (`governor.monitor`), `{"adapter": "none"}` by default; `phoenix` exports each write's `memory.remember` span and triage's `decision.memory-triage` spans. |
| `GOVERNOR_TLS__CERTFILE`, `GOVERNOR_TLS__KEYFILE` | The service certificate. Without them it serves plain HTTP, for tests only. |
| `GOVERNOR_PORT` | 8443 in the image. |

## Migrating to Mem0 (plan 4.5)

With `GOVERNOR_MIGRATE_TO` set, the store is the core's `CompositeMemoryStore` over `GOVERNOR_STORE` (the primary, the filesystem store) and the new store (Mem0, [decision record 0029](../../docs/decisions/0029-mem0.md)):

- every write goes to both, and is acknowledged only when both stored it, so a write while Mem0 is down is a `memory_unavailable` error the outbox retries (the primary already has it, and the retry is idempotent in both);
- recall reads `read_from` (the primary by default) and falls back to the other store while that one is down, so memory works with Mem0 stopped;
- once the service has started, it copies every item the primary holds into Mem0 in the background, retrying every `copy_retry_seconds` while a store is down, until the copy completes. Items Mem0 already has are skipped, so the copy can run again after any restart.

If either store does not start (the null store), the migration is left out with an error in the log.

In compose the service is on the internal `memory` network with only the gateway and the engine (whose JWKS it reads), and on the internal `guard` network to reach guard-service, so the worker cannot reach it and it has no route out (`apps/mrg-cli/tests/compose` checks both). It also joins `mem0-store`, the Mem0 server's internal network, which holds only the two of them.

Tests: `tests/unit/test_auth.py` (token checks and the JWKS cache), `test_tools.py` (scoping, engine-only writes, redaction, failures), `test_app.py` (the service over HTTPS with the real store and Presidio, and the composition root), `test_migration.py` (the migration's wiring, the service with Mem0 down, and the background copy), `test_classifier.py` (G5: order, block, redact, failure, and the real path through guard-service's app), `test_triage.py` (triage's modes, drops, fallback, escalation, fail-closed paths, spans and the calibration gate). `tests/live/test_live_triage.py` triages new items on a live Jev and Haiku 5.5 through a loopback agentgateway (paid, on demand: set `MRG_TRIAGE_LIVE_URL`); `tests/live/test_live_g5.py` measures G5's `guard.injection@v1` link on poisoned and ordinary memories the same way (`MRG_G5_LIVE_URL`). The compose layer runs the image with a token the engine's keys sign.
