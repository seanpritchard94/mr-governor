# 0017. The gateway configuration: tokens, the compiled policy, readiness and the access log

- **Status:** accepted (subphase 2.3; the review-queue section "Phase 2.3 (gateway configuration)" asks a human to confirm the judgment calls)
- **Date:** 2026-12-27
- **Builds on:** [0001](0001-spike-s1-agentgateway-mcp.md) (agentgateway v1.8.1), [0011](0011-identity-and-token-refresh.md) (identity), [0012](0012-network-isolation.md) (networks), [0014](0014-policy-compiler.md) (the compiled policy)
- **Code:** `infra/agentgateway/config.yaml` and `render-config.sh`, `infra/compose/` (`init.sh`, `compose.yaml`), `adapters/gateway-agentgateway` (`access_log.py`), `services/engine` (`POST /v1/logs`), `adapters/launcher-docker` (the readiness probe), `packages/governor-core` (`ProbeTokens`, `VisitTokens.probe`, `CallLogWriter`)

## Context

Plan 2.3 turns the compose stack's pass-through gateway into the enforcement
point: JWT authentication on the MCP listener against the engine's JWKS, the
compiled rules from 2.2 with `tools/list` filtered by role, routing to each
run's tool containers, and an access log carrying each token's `sub` and
`jti`, streamed to the engine. The review queue added the launcher's
two-token readiness probe (1.9 item 8), the engine-only tools still offered
to the agent (1.7 item 8), the refused-call parity scenarios (1.8 item 9),
the LLM listener's `set-cookie` (spike S4 finish, item 5), the start order
for the JWKS (2.1 item 4) and hybrid storage (1.7 item 4).

## Decision

1. **The deployed configuration is the template plus the domain's compiled
   policy.** `init` renders `infra/agentgateway/config.yaml` with
   `render-config.sh` on every `up`: the control address, a fresh session key
   and `infra/agentgateway/policy/<MRG_DOMAIN>/mcp-policies.yaml` inserted
   under `mcp.policies`, beside:

   ```yaml
   jwtAuth:
     mode: strict
     issuer: https://engine:8443
     audiences: [mcp-gateway]
     jwks:
       url: https://engine:8443/.well-known/jwks.json
   ```

   The gateway trusts the engine's certificate through `SSL_CERT_FILE`,
   pointing at a bundle of the system CAs and the stack's CA that `init`
   writes (so a live provider's public certificate still verifies; v1.8.1's
   `jwks.url` takes no TLS settings of its own). A shell script rather than
   a YAML library, because `init` runs in a slim image; a unit test parses
   its output for both domains.
2. **`tools/list` filtering is the compiled `mcpAuthorization`.** The gateway
   lists only what a token's role may call, so the agent is no longer offered
   engine-only tools (settles 1.7 item 8). The compose runs check every model
   call's offered tools against the domain's agent roles.
3. **Routing stays one endpoint per run** (record 0001), at the launcher's
   `network_alias`, bound by the compiled static rule (record 0014). The
   launcher adds **no rule per endpoint**: record 0014 measured that the
   global rule binds every endpoint and that an endpoint rule cannot widen
   it, so a second rule would add an admin write and an ordering constraint
   for no added refusal.
4. **The readiness probe uses two tokens** (settles 1.9 item 8).
   `LaunchRequest` gains `probe: ProbeTokens | None` (`own`, `foreign`). The
   engine mints its run's engine token before launching (it was minted just
   after) and passes it as `own`; `VisitTokens.probe` mints `foreign`, a
   `catalog` token (which may call no tool) for a fresh run id
   `mrg-probe-<hex>` that names no run, living 10 minutes. The registrar polls
   `initialize` with `own` until 200, then requires 403 for `foreign`; a 200
   for `foreign` fails the launch at once (the endpoint would serve any run).
   Without probe tokens it probes with none, so against a token-checking
   gateway the launch times out on 401: closed.
5. **The access log streams to the engine over OTLP/HTTP.**
   `frontendPolicies.accessLog` adds `jwt_sub`, `jwt_jti`, `jwt_role`,
   `jwt_run_id`, `mcp_method` and `mcp_tool` (`ACCESS_LOG_FIELDS`), and exports
   every record to `https://engine:8443/v1/logs` (`protocol: http`, verified
   against the stack's CA). The export carries a bearer key (`backendAuth`
   with `key.value.file`): `init` writes a fresh random key on every `up` into
   the admin socket's volume, readable by the gateway (owner) and the engine
   (group) only. Without the key the endpoint answers 401, so the worker,
   which can reach the engine, cannot forge the gateway's record. The
   adapter's `decode_export` turns the protobuf export into typed
   `AccessLogEntry` values and `call_record` into the core's `CallRecord`
   (only an MCP `tools/call` with a `sub`, a `jti` and a qualified tool;
   `reason: Authorization` is `denied`; the MCP kit's `get_job_status` is
   marked). The engine appends each record to its call log, which must accept
   appends (`CallLogWriter`; the in-memory one does), so 2.1's refresh check
   now reads the gateway's own tally in the compose stack.
6. **Measured on v1.8.1** (a scratch run of the pinned image against stub
   servers): the OTLP export is protobuf, scope `agentgateway.access`, one
   record per request with the added fields as attributes, and the key in
   `authorization: Bearer`. A call refused by a tool-call limit is logged with
   `reason: RateLimit` but **without** `mcp_method` or `mcp_tool`, so it is an
   entry and not a call record. A foreign-run token is logged `403`
   `reason: Authorization` without MCP fields, and a bad token `401`
   `reason: JwtAuth` without claims. `transformations.response.remove:
   [set-cookie]` under `llm.policies` drops the upstream cookie and keeps the
   other headers.
7. **Start order: the engine first, then the gateway, then the worker.** The
   gateway fetches the engine's JWKS and exports to the engine, and a gateway
   that started first would cache an empty key set for one `max-age`
   (settles 2.1 item 4). The engine needs neither the gateway nor the worker
   until a run starts.
8. **File storage stays** (`config.storage.mode` unset, so `file`; settles
   1.7 item 4 and S1/S2 item 9's revisit). `hybrid` needs a database the stack
   does not run, and with one gateway per stack the file is enough. A
   reload still resets the gateway's tool-call buckets (record 0001); reloads
   are allowed mid-run, because every launch and removal is one, and the
   refresh check against the streamed call log stays the binding control.
9. **The visit fence checks the caller's `sub`** (settles the 2.3 part of
   open finding 10). The launcher's `target_policies` make the gateway set
   `x-mrg-caller-sub` from the verified token on every request to a tool
   server (measured: a value the client sent is overwritten). The MCP kit
   refuses a fenced call whose caller is neither the open visit's `sub` nor
   the caller that opened the visit (the engine's token), with
   `visit_closed`, so a finished visit's token cannot change the next
   visit's ledger. The header is trusted because only the gateway reaches a
   tool server (record 0012). A call with no header (an in-process server)
   is checked for an open visit only; a server behind the gateway sets
   `MRG_MCP_REQUIRE_CALLER`, so a call that names no caller is refused there.

## Consequences

- Every MCP request in the compose stack needs a token the engine signed for
  the endpoint's run: a missing or foreign token gets 401 or 403 before any
  MCP handling, and each role sees and calls only its tools.
- The call log is in memory, so a restarted engine forgets the gateway's
  record (the run is lost with it in Phase 2), and it grows with every call
  until the engine restarts. 2.4's `CallLog` adapter replaces it.
- The worker's events are still unverified: 2.4 makes the audit subscriber
  compare them with this record.
- The LLM listener still accepts any caller on the control network; 3.3 adds
  its token check.
- Rotating the access-log key needs the `gateway-admin` volume removed and a stack `up` (init makes the key once per volume; both sides read the file;
  the engine reads it at start).
