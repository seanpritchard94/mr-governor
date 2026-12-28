# 0011: Identity, phase tokens and their refresh

As of 2026-12-27. Subphase 2.1.

## Context

Architecture 7.1 gives each phase visit a JWT that names a role, lives minutes and is renewed through the engine only while the visit is open, before its deadline and within its budget as the gateway recorded it (`CallLog`). It also asks for an engine token per run and a short-lived `catalog` token. Phase 1 used the core's stub issuer, and its phase tokens lived for the visit's deadline plus ten minutes, so nothing renewed them. Spike S1 (record 0001) found that agentgateway requires a `kid`, caches the JWKS for its `max-age` (at least 60 s) and does not refetch on an unknown `kid`. Review queue items S1/S2 4 and 8 left the budget control and key rotation to this subphase.

## Decision

1. **`adapters/identity-local`** implements `CredentialIssuer`: RS256 tokens with a `kid`, the claims of 7.1 plus `iat` and `nbf`, keys on the engine's own volume (`engine-keys` in compose, mounted nowhere else). Rotation is pure (`plan_rotation`) and runs on the engine's clock at every mint and JWKS read: a new key is published `publish_ahead` (10 minutes by default, more than twice the JWKS `max-age`) before it signs, and a replaced key stays published for `max_token_ttl` (13 hours, longer than the engine token) and is then deleted. On a fresh volume the first key signs at once. A request longer than `max_token_ttl` is refused.

2. **The engine serves the JWKS** at `GET /.well-known/jwks.json` with `Cache-Control: public, max-age=60` (`JWKS_MAX_AGE_SECONDS` in the core, which the adapter checks `publish_ahead` against).

3. **`VisitTokens` (`governor_core.engine.tokens`) decides; the issuer only signs.** It mints a visit's first phase token, renews it, and closes the visit when the worker's run ends (before the engine's `cancel_jobs`), so its last token dies within its lifetime. Phase tokens live `token_ttl_seconds` (5 minutes by default) and never past the visit's deadline: the issuer is asked for `min(ttl, deadline - now)`, so no token is valid after the deadline, and a refresh past it finds an expired token.

4. **The refresh endpoint** is `POST /tokens/refresh` on the engine, with the current phase token as the bearer token. The engine recognises a token by the SHA-256 of its text among the tokens it minted for open visits, so it needs no signature check of its own and no access to the verifying side of the issuer; the engine token and the catalog token are never renewable. It answers `200` with `{token, expires_at}`, `401` for a missing, unknown or expired token, and `403` with a `reason` (`visit_closed`, `deadline_passed`, `budget_spent` with its `dimension`). The budget check charges `spend_of(call_log.records(sub))` against the visit's budgets, so job-status polls are not counted and denied calls are. This is a departure in mechanism only: the architecture names the check, not how the engine identifies the token.

5. **The worker refreshes at half-life.** `PhaseSpec` carries `token_expires_at` and `refresh_url` (from the engine's `public_url`). The worker's session uses `RefreshingBearer` (`governor-runtime`), an `httpx` auth that renews the token once half its lifetime has passed, through its own client to the engine (so an engine refusal is never read as a gateway refusal). After a `401` or `403` it stops asking and keeps the dying token; after a network failure it tries again 5 s later. The worker does no authorization: whether to renew is the engine's decision.

6. **The engine token** (`<run>/engine`, audience `mcp-gateway`, 12 hours) is minted before preflight, which finds the dataset fingerprint, so it carries no `mem_scope` yet. Phase tokens carry `mem_scope = <domain>:<fingerprint>` once preflight has found one. Phase 4 (memory) re-mints the engine token after preflight or chooses another scope source.

7. **The catalog token** (`VisitTokens.catalog_token`: `<run>/catalog`, role `catalog`, 30 seconds, audience `mcp-gateway`) exists for 6.6 and preflight's catalog checks; nothing uses it yet.

8. **`CallLog` in the engine.** `WorkflowEngine` takes a `call_log` (required, the port fails closed). The engine service selects it like any adapter; the only one until 2.4 is the in-memory stub, which is empty, so in compose refresh is bounded by the visit's deadline alone until 2.4 streams the gateway's access log into it. In-process tests pass the fake gateway's call log, so the real tally bounds refresh there.

## Consequences

- A hung or compromised worker keeps a token at most one lifetime (5 minutes) past the end of its visit, and no token outlives its visit's deadline.
- 2.3 configures `jwtAuth` with `issuer: https://engine:8443`, `audiences` and `jwks.url: https://engine:8443/.well-known/jwks.json`. The gateway must be able to reach the engine, and a gateway that fetched the JWKS before the engine first created its key would need to refetch (its cache lives at most `max-age`).
- 2.4 provides the `CallLog` adapter; until then the budget part of the refresh check is proven only in process.
- Expiry is not enforced in compose until 2.3, so the worker's refresh against the real engine is proven by unit tests and the in-process engine tests, not yet end to end.
