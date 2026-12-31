# 0040: memory-service, its token checks and the memory scope claim

As of 2026-12-28. Subphase 4.1. (2.2's policy compiler merged meanwhile.)

## Context

Architecture 7.5 puts learned memory in its own MCP service behind the gateway, with two tools (`recall_memory` for most roles, `remember` for the engine role only), a `MemoryStore` strategy inside, scope taken from the forwarded token's `mem_scope` claim, synchronous writes that fail when the store is down (so the engine's outbox is the only retry loop), and Presidio redaction on every write as G5's first step, enforcing from the start (design review item 11). Spike S1 (record 0001) found that agentgateway's `jwtAuth` strips the caller's `Authorization` header, and that a per-target `transformations.request.set` with `jwt.rawToken.unredacted()` forwards it to one target only. Record 0011 item 6 left open which `mem_scope` the run's engine token carries, because it is minted before preflight finds the dataset.

## Decision

1. **Three new projects.** `adapters/memory-fs` (the reference `MemoryStore`: one JSONL file, appended and synced per write, idempotent by key, a torn last line cut, any other bad line refusing every call), `adapters/guard-presidio` (the `Guard`: Presidio's analyzer with spaCy's small English model, replacing each finding by `<ENTITY_TYPE>`, never blocking) and `services/memory-service` (the MCP server, HTTPS, its own container).

2. **The tool contract lives in the core** (`governor_core.memory`): target `memory`, `memory/recall_memory`, and `memory/remember` marked engine-only, so the policy model refuses it in any agent role. Packs add `MEMORY_CATALOG` to their tool catalogs (`with_memory`), and memory-service's tests check its listing against it. `remember` takes `content`, `kind`, `evidence`, plus `idempotency_key` (the outbox's `run_id/phase/seq`) and an optional `source_hash` (the content hash 4.2 records on each item), which 7.5's sketch left out.

3. **memory-service checks every call itself.** It verifies the forwarded token against the engine's JWKS (RS256, `kid`, issuer, audience `mcp-gateway`, expiry), and answers `401` to any MCP request without a valid one. The scope is the token's `mem_scope`; neither tool takes a scope argument, and an unknown argument is refused rather than ignored, so a caller cannot even try. A token without `mem_scope` may not recall or write. `remember` needs a token whose `sub` is the run's engine subject (`governor_core.engine.tokens.engine_subject`, `<run_id>/engine`), the second line behind the gateway's role policy, and an idempotency key under `<run_id>/`, so no run can shadow another run's writes.

4. **Redaction fails closed.** The content and every string in the evidence pass through the guard before the store sees them; `Block` refuses the write, and a guard that raises refuses it too. Evidence keys must be short identifiers, so they carry no free text and need no redaction. The default entities are the identifiers of a person (names, contact details, card and bank numbers, network addresses, identity numbers). Organizations, places, dates, nationalities and URLs are off by default, because in a run's facts they are mostly column and library names. The guard runs offline: the spaCy model is a pinned wheel and `tldextract` uses its bundled suffix list.

5. **The memory scope claim.** `mem_scope` is `<domain>:<key>`, opaque to memory-service (at most 256 characters). The key is what the domain's memory policy derives: for data science the schema hash, or `--dataset-id` when given (4.2); until 4.2 adds it to `Proceed`, the core's `<domain>:<fingerprint>` that phase tokens already carry (4.2 replaced that fallback: record 0041). **The engine's control-plane token stays scope-less.** The engine's memory calls (priming at phase start and the outbox's writes, 4.3) each use a short-lived engine token minted for that use, with the run's engine `sub`, the engine role and the scope, which the outbox stores with each item. The outbox delivers after the run's visits, and after the run ends while memory is down, so a token minted per delivery never outlives its use and the engine's session never swaps tokens mid-run.

6. **Network.** memory-service joins one internal network, `memory`, with the gateway (its only caller) and the engine (whose JWKS it fetches). The gateway binds no listener there (since record 0048 it binds one, `memory-decisions`, for memory-service's triage). The worker and the tool servers cannot reach it, and it has no route out; the compose network test checks every path.

## Consequences

- **What 2.3 must wire** (the gateway is still a pass-through):
  - register `memory` (`https://memory-service:8443/mcp`, `backendTLS` with the stack's CA and hostname `memory-service`) on each run's endpoint, beside the run's tool server, with `transformations.request.set: {authorization: '"Bearer " + jwt.rawToken.unredacted()'}` on that target only;
  - serve it on the shared `/mcp` endpoint too, for the outbox's deliveries after a run's endpoint is gone, and let engine roles call memory tools there (2.2's compiled run binding admits only the `catalog` role on `/mcp`);
  - send a valid token on the launcher's readiness probe, since memory-service answers `401` without one;
  - load the compiled policy, recompiled here: both domains' engine roles now name `memory/recall_memory` and `memory/remember` (4.4 adds recall to agent roles).
- **What 4.3 must build:** the per-use memory tokens of item 5 (a `VisitTokens` method), and the outbox that stores the scope and the idempotency key with each item.
- Until 2.3, the compose layer proves the service by calling it from the engine's container, with tokens the engine's own keys sign; nothing reaches it through the gateway yet.
- presidio-analyzer caps numpy below 2.5, which the workspace overrides, so ds-tools keeps numpy 2.5.
