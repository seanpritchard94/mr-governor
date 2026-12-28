# memory-service

The MCP facade over a `MemoryStore` (architecture 7.5, plan 4.1). It serves two tools, the contract mr-governor defines (`governor_core.memory`), over HTTPS behind agentgateway:

- `recall_memory(query, kinds?, k?)`: items in the caller's scope, most relevant first, labelled as data from earlier runs.
- `remember(content, kind, evidence?, idempotency_key, source_hash?)`: store one fact. Engine only.

Every call is checked here, whatever the gateway checked:

1. **The forwarded token.** The gateway forwards the caller's token to memory-service only. It is verified against the engine's JWKS (RS256, `kid`, issuer, the `mcp-gateway` audience, expiry), and the JWKS is cached for its `max-age` with at most one refetch per 10 s for an unknown `kid`. A request to the MCP endpoint without a valid token gets `401` before any MCP handling.
2. **The scope is the token's `mem_scope`.** Neither tool takes a scope (an unknown argument is refused), and a token without `mem_scope` may neither recall nor write.
3. **Writes come from the engine**: the token's `sub` must be `<run_id>/engine`, and the idempotency key must start with `<run_id>/`.
4. **Redaction before storing (G5).** The content and every string in the evidence go through the guard (`guard-presidio`); a guard that fails refuses the write. Evidence keys must be short identifiers.
5. **The store answers synchronously**, and an unavailable store is an error result (`memory_unavailable`), so the engine's outbox is the only retry loop.

Error results carry a `refusal_code`: `unauthenticated`, `no_memory_scope`, `forbidden`, `invalid_params`, `blocked`, `guard_unavailable`, `memory_unavailable`, `unknown_tool`.

## Configuration (`GOVERNOR_` variables)

| Variable | Meaning |
|----------|---------|
| `GOVERNOR_STORE` | The `MemoryStore` adapter, for example `{"adapter": "fs", "options": {"root": "/memory"}}`. Fails open to the null store, which refuses writes. |
| `GOVERNOR_GUARD` | The redaction guard, `{"adapter": "presidio"}` by default. Fails closed. |
| `GOVERNOR_TOKENS` | `{"jwks_url": "https://engine:8443/.well-known/jwks.json", "issuer": "https://engine:8443", "audience": "mcp-gateway", "ca_file": ...}` |
| `GOVERNOR_TLS__CERTFILE`, `GOVERNOR_TLS__KEYFILE` | The service certificate. Without them it serves plain HTTP, for tests only. |
| `GOVERNOR_PORT` | 8443 in the image. |

In compose the service is on the internal `memory` network with only the gateway and the engine (whose JWKS it reads), so no other container reaches it and it has no route out (`apps/mrg-cli/tests/compose` checks both).

Tests: `tests/unit/test_auth.py` (token checks and the JWKS cache), `test_tools.py` (scoping, engine-only writes, redaction, failures), `test_app.py` (the service over HTTPS with the real store and Presidio, and the composition root). The compose layer runs the image with a token the engine's keys sign.
