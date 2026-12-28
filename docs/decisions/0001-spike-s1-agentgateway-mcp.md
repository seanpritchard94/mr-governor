# 0001. Spike S1: agentgateway as the MCP gateway

- **Status:** accepted (spike result; the review-queue entries under "Spikes S1 and S2" ask a human to confirm the design changes)
- **Date:** 2026-12-27
- **Spike code:** [`spikes/s1-agentgateway-mcp/`](../../spikes/s1-agentgateway-mcp/README.md); raw evidence in [`results/s1-results.json`](../../spikes/s1-agentgateway-mcp/results/s1-results.json)
- **Feeds:** 0.5, 1.9, 2.1, 2.2, 2.3, 2.4, 6.6
- **Amended by:** [0013](0013-policy-compiler.md): the run binding is one static compiled rule on the request path, so it no longer depends on the launcher writing a rule per endpoint first

## Context

Architecture section 7.1 puts all tool authorization in agentgateway: it
checks the engine's phase token against the engine's JWKS, filters
`tools/list` by role, authorizes each `tools/call` with CEL rules that the
policy compiler (2.2) writes from the lifecycle, routes each call to the
run's own ds-tools container, counts tool calls per phase visit, and logs
every call as the audit record. The plan calls the CEL question its largest
single risk: if CEL could not express the role policy, section 7.1 would
need rework before Phase 2.

Plan 0.2 asks S1 to pin a release and confirm each of those features. The
spike ran agentgateway **v1.8.1**, the latest stable release on 2026-12-27
(`cr.agentgateway.dev/agentgateway:v1.8.1@sha256:d6298255637ec9712b02287d7eb097dc419dd2093b0946567714b51838b9b695`,
source commit `b22a72a0`), in Docker, in front of stub MCP servers built
with the Python MCP SDK (2.4.1, streamable HTTP): two runs' ds-tools
containers and a shared memory server. Tokens were RS256 JWTs signed with a
key generated for the run, with the claims in section 7.1, verified against
a JWKS served over HTTPS. A toy lifecycle (`lifecycle.yaml`) compiles into
the gateway configuration (`compile_policy.py`), the way 2.2 will.
`run_spike.py` runs every check below and writes the results.

## Decision

**Keep agentgateway as the MCP gateway, pinned at v1.8.1 by digest. CEL
expresses the role policy, so the plan's largest risk is retired.** Three
parts of section 7.1 change, because the release works differently from
what the architecture assumed:

1. **Per-run routing uses one MCP endpoint per run.** The launcher (1.9)
   registers `/runs/<run_id>/mcp` through the gateway's admin config API,
   with that run's ds-tools container and the shared targets, and an
   endpoint `authorization` rule `jwt.run_id == "<run_id>"`. The worker gets
   the endpoint URL in its `PhaseSpec`. Routing by the token's `run_id`
   alone is not possible in this release (see the table).
2. **Denials are not HTTP 403.** A role denial is HTTP 400 with JSON-RPC
   error `-32602 "unknown resource"`; the run binding gives 403; a bad token
   401; an exhausted tool-call budget HTTP 200 with an `isError` result.
3. **Tool-call budgets at the gateway are a speed bump, not the binding
   limit.** They work per `jwt.sub`, but every configuration reload resets
   them, and registering a run is a reload. The engine's refresh check
   against `CallLog` (2.1) stays the binding control: a worker can overspend
   by at most one token lifetime.

The compiled policy has this shape (generated, from
`config/agentgateway.yaml`):

```yaml
mcp:
  gateways: mcp
  prefixMode: always
  policies:
    jwtAuth:
      mode: strict
      issuer: https://engine.mrg.local
      audiences: [mcp-gateway]
      jwks: {url: https://jwks:8443/jwks.json}
    mcpAuthorization:
      rules:
      - allow: jwt.role == "ds.cleaning" && (mcp.tool.target + "/" + mcp.tool.name) in ["ds-tools/list_datasets", "ds-tools/get_stats", "ds-tools/cast_dtype", "ds-tools/get_job_status", "memory/recall_memory"]
      - allow: jwt.role == "catalog" && mcp.methodName == "tools/list"
      # The deny overlay is a require rule, so an evaluation error fails closed.
      - require: '!has(jwt.deny) || !((mcp.tool.target + "/" + mcp.tool.name) in jwt.deny)'
    localRateLimit:
      conditional:
      - condition: mcp.methodName == "tools/call" && jwt.role == "ds.cleaning" && !((mcp.tool.target + "/" + mcp.tool.name) in ["ds-tools/get_job_status"])
        type: requests
        maxTokens: 3
        tokensPerFill: 3
        fillInterval: 8760h
        key: jwt.sub
  targets:      # /mcp: long-lived targets only
  - name: memory
    mcp: {host: http://memory:8000/mcp}
    policies:   # only memory-service gets the caller's token (section 7.5)
      transformations:
        request:
          set: {authorization: '"Bearer " + jwt.rawToken.unredacted()'}
  endpoints:    # one per run, added and removed at run time
  - path: /runs/run-a/mcp
    targets:
    - name: ds-tools
      mcp: {host: http://ds-tools-run-a:8000/mcp}
    - name: memory   # same as above
    policies:
      authorization:
        rules:
        - require: jwt.run_id == "run-a"
```

Run registration, as the spike did it:

```mermaid
sequenceDiagram
  participant L as Launcher (engine)
  participant A as agentgateway admin API
  participant G as agentgateway MCP listener
  participant W as Worker
  L->>A: PUT mcp.policy "/runs/run-b/mcp:authorization" (require jwt.run_id == "run-b")
  L->>A: PUT mcp.target ds-tools and memory at /runs/run-b/mcp
  Note over A,G: each PUT is validated and written to the config file, then the file watcher reloads it
  L->>G: poll initialize with a run-b token until it returns 200 (under 0.4 s)
  W->>G: POST /runs/run-b/mcp (run-b phase token)
  G-->>W: served by ds-tools-run-b
  W->>G: POST /runs/run-b/mcp (run-a token)
  G-->>W: 403 authorization failed
  L->>A: DELETE the two targets, then the policy, at run end
  G-->>W: 404 route not found
```

## Questions, answers and evidence

Every row cites a check in `run_spike.py`, whose output is in
`results/s1-results.json` under the key given. Source references are to
agentgateway v1.8.1 (`crates/agentgateway/src/`).

| Question (plan 0.2) | Answer | Evidence |
|---|---|---|
| JWT authentication against a remote JWKS | **Yes.** `jwtAuth` with `jwks.url` fetches the JWKS over HTTPS (system trust store; the spike set `SSL_CERT_FILE` to its dev CA). Valid tokens pass. No token, a bad signature, an unknown `kid`, a wrong audience, a wrong issuer and an expired token each get HTTP 401 `authentication failed` with a `WWW-Authenticate: Bearer` header, before any MCP handling. The JWKS is cached for 15 minutes, or the response's `Cache-Control: max-age` (at least 60 s), and is not refetched when a token has an unknown `kid`; `kid` is required. | `jwt_remote_jwks` (seven cases, and the JWKS server's access log line). Cache rules: `resource_manager.rs` (`ttl_from_headers`, `MIN_HTTP_REFRESH`), `http/jwt.rs`. |
| CEL access to custom claims (`jwt.role`, `jwt.deny`) and to `mcp.tool.target`, `mcp.tool.name` | **Yes.** Custom claims are plain CEL fields. `mcp.tool.target` and `mcp.tool.name` are the unprefixed parts, so rules keep the lifecycle's `target/tool` form. The full allow and deny matrix for three roles over ten tools matched the lifecycle exactly (no mismatches). The deny overlay removes a tool from `tools/list` and refuses its call; an extra claim cannot widen a role. Rule semantics: any `deny` wins, then every `require` must hold, then any `allow`; an evaluation error makes `allow` and `require` false (fail closed) and `deny` false (fail open), which is why the overlay is a `require`. | `cel_claims_and_tool_names` (`matrix`, `mismatches: []`), `deny_overlay`. Semantics: `http/authorization.rs`. |
| `tools/list` filtering | **Yes.** Each role lists exactly its own tools, for example `ds.cleaning` sees `ds-tools_cast_dtype, ds-tools_get_job_status, ds-tools_get_stats, ds-tools_list_datasets, memory_recall_memory`. | `cel_claims_and_tool_names.matrix.*.tools_list`. |
| Can a rule allow listing a tool without allowing calls (the `catalog` role)? | **Yes.** `mcp.methodName` tells `tools/list` from `tools/call`. The rule `jwt.role == "catalog" && mcp.methodName == "tools/list"` lists all ten tools and refuses all ten calls. | `catalog_list_without_call`. Upstream test `test_mcp_authorization_method_name_distinguishes_list_from_call` (`mcp/rbac.rs`). |
| Tool-name prefix format when targets are multiplexed | **`<target>_<tool>`, with an underscore**, not `target/tool` as section 7.2 says. With `prefixMode: always` names are prefixed even when an endpoint has one target, so adding a target never renames tools. Unprefixed or slash names are not found (HTTP 500, `-32603 failed to send message`). Target names may hold only lowercase letters, digits, `-` and `.`; `_` and `+` are reserved, and a config with `memory_store` is rejected at load. | `prefix_format` (including the rejected name's error). `types/agent.rs` `validate_mcp_target_name`. |
| How is a per-run target registered (admin API or naming convention)? | **Admin API, as a per-run endpoint.** `PUT /api/config/resources/mcp.policy/{id}` and `PUT /api/config/resources/mcp.target` add `/runs/<run_id>/mcp`; the run was routable under 0.4 s after the first PUT in every run (`registration_to_routable_seconds`); `DELETE` removes it (then HTTP 404 `route not found`). The policy goes first, and the launcher stops if that PUT fails (a targets PUT alone would create an unbound endpoint), so the endpoint never exists without its binding; removal goes the other way (targets, then the policy), as the driver does, because an endpoint that still has targets but no binding policy would serve any run's token. No naming convention exists: a `dynamic` backend whose host is built from `jwt.run_id` loads but every request fails with HTTP 500 `no backends available` (log: `invalid backend type`), because MCP targets accept only static backends; and two `ds-tools` targets with `condition: jwt.run_id == ...` are rejected at load (`duplicate mcp target name "ds-tools"`). The admin API has no authentication. In file mode (the default) it validates the change and writes the config file, and its HTTP 200 means only that: the reload comes later from the file watcher, so the 200 does not mean the run is routable (when the watch was lost, PUTs still returned 200 and the run never became routable). An invalid change is refused and the old config keeps serving. | `per_run_target` (`admin_put_*`, `registration_to_routable_seconds`, `routable_after_last_put_seconds`, `after_deregistration`, `rejected_dynamic_backend`, `rejected_conditional_targets`), `config_file_rename_watch` (`admin_put_status`, `run_b_routable_after_seconds: null`). `types/agent.rs` (`TryFrom<Backend> for SimpleBackend`); admin routes and `write_validated_config` in `ui.rs`; reloads in `state_manager.rs`. Variant configs: `config/variants/`. |
| Routed by the token's `run_id`, and required by a rule to match it | **Yes, by path plus a rule.** A run-a token on `/runs/run-a/mcp` is served by `ds-tools-run-a`; a run-b token there gets HTTP 403 `authorization failed` on every request, `initialize` included, and the reverse holds for run-b. The shared `/mcp` endpoint has no ds-tools at all. | `per_run_target` (`run_a_token_on_run_a.server`, `run_b_token_on_run_a`, `run_a_token_on_run_b`, `shared_endpoint_tools`). |
| Tool-call limits keyed by `jwt.sub` | **Yes, with caveats.** One `localRateLimit` conditional entry per budgeted role, keyed by `jwt.sub`, never refilling within a visit (8760 h), skipping job-status tools. Three counted calls pass, the fourth is refused; job-status calls never count; a refreshed token (same `sub`, new `jti`) stays limited; another `sub` is unaffected. Caveats: **every configuration reload resets the buckets** (registering another run restored the count to full); denied calls are charged; buckets are per gateway instance, at most 65,536 per rule with the least used dropped; at most 64 conditional entries. | `tool_call_limits_by_sub` (`counted_calls`, `call_over_budget`, `refreshed_token_same_sub`, `denied_call_then_allowed_call`, `reload_reset`). `http/localratelimit.rs` (`MAX_BUCKETS`), `types/local.rs` (`validate_local_conditional_policies`). |
| Access logs that carry JWT claims and can be streamed | **Yes.** One JSON line per MCP request on stdout with `jwt.sub`, `mcp.method.name`, `mcp.target`, `gen_ai.tool.name`, status, and on a denial `error` and `reason: Authorization`. `accessLog.add` adds CEL fields (here `jwt_sub`, `jwt_jti`, `jwt_role`, `jwt_run_id`, `mcp_method`, `mcp_tool`). `accessLog.otlp` exports the same record as an OTLP log, which the spike's collector wrote to a file. | `access_log`, `results/access-log-sample.jsonl` (an allowed and a denied call). |
| What does a denial look like on the wire? | **Role denial: HTTP 400, JSON-RPC `{"code": -32602, "message": "unknown resource"}`**, the same reply as for any tool outside the role's list, whether it exists or not (`ds-tools_no_such_tool` is refused by CEL before any lookup, so a caller cannot probe for tools). Deny overlay: the same. `-32602` alone is not a denial: the gateway also uses it for invalid parameters, and MCP servers return it for bad arguments, so only the message `unknown resource` marks a denial. Wrong run endpoint: HTTP 403 `text/plain` `authorization failed`. No or bad token: HTTP 401. Over budget: HTTP 200 with `result.isError: true` and text `rate limit exceeded (retry after ...; limit 3, remaining 0)`, plus `x-ratelimit-*` headers. Unknown target prefix: HTTP 500, `-32603`. The access log marks a denial with `reason: Authorization`. | `denial_on_the_wire` (`denial_same_as_unlisted_missing_tool: true`; the verdict checks every case's status and body). `mcp/mod.rs` (the comment above `Error::Authorization => "unknown resource"`; `Error::InvalidParams` also maps to `-32602`). |

Two further findings, not asked for:

- **Token forwarding.** `jwtAuth` removes the caller's `Authorization`
  header before the upstream call. A per-target
  `transformations.request.set` with `jwt.rawToken.unredacted()` forwards
  it to memory-service only, which section 7.5 needs (memory validates the
  token itself). The memory stub received the bearer token and the ds-tools
  stub did not (`token_forwarding`).
- **Config file handling.** On first start without `SESSION_KEY` the gateway
  generates a session key and writes it into its own config file (the
  file must be writable anyway, see Consequences). Replacing the config
  file by rename (a rejected config, then a good one) broke the file
  watch: in some runs the good file was still loaded, in others not even
  that, and in every run later in-place admin API writes returned 200 and
  triggered no reload (a restart was not tried; see `rename_outcomes`). In-place writes
  alone never broke it. Seen on a Docker Desktop for macOS bind mount and not
  investigated further (`config_file_rename_watch`).

## Consequences

- **CEL is enough.** The 2.2 compiler emits the rules above: one `allow` per
  role, the `catalog` list-only rule, the `deny` overlay as a `require`, one
  budget entry per role, one endpoint per run. Section 7.1's policy model
  stands.
- **Workers and the engine handle a JSON-RPC error, not a 403.** The worker
  (1.5, 2.4) turns a `tools/call` JSON-RPC error into an error tool result.
  The engine's tool facade (0.4, 1.4) treats a `-32602` error whose message
  is `unknown resource` as a denial and fails the run (other `-32602`
  errors are bad arguments, not denials); preflight's list check still catches a missing
  grant first. 2.6's tests assert these codes.
- **Prompts and the worker see `ds-tools_get_stats`**, while roles, the
  lifecycle and CEL keep `ds-tools/get_stats`. Lifecycle validation (0.5)
  must reject target names outside `[a-z0-9.-]`.
- **The launcher talks to the admin API** (1.9), which must listen only on
  a network that only the engine can reach (2.5), since it has no
  authentication. A 200 from the admin API is not readiness: the launcher
  polls `initialize` on the run's endpoint with a token for that run until
  it returns 200, and checks that a token for another run gets 403, before it hands the URL to the worker, and fails the
  launch on a timeout. A 401 is no readiness signal: the policy PUT alone
  creates the endpoint, which then authenticates but has no targets. At
  run end it deletes the targets before the binding policy. Nothing
  replaces the config file by rename.
- **The gateway budget is advisory.** 2.1's refresh check against `CallLog`
  is the binding control, with the overspend bound the plan already names. A
  rate limit service (`mcp.policies.remoteRateLimit`; spike S2 exercised the
  protocol) would survive reloads and gateway replicas if a tighter bound is
  needed.
- **Key rotation** (2.1) must publish a new key at least one JWKS cache
  lifetime before signing with it; the JWKS should be served with a short
  `max-age`.
- **Deployment** (1.7, 2.3) sets `SESSION_KEY`, so the gateway never writes
  a generated key into its config and every replica encrypts MCP session
  IDs with the same key. The config file stays writable: in file mode every
  run registration is a write to it, so it cannot be mounted read-only.
  Each replica has its own file, so with more than one replica a
  registration must reach every replica, and the launcher polls each one.
  `config.storage.mode: hybrid`, which keeps admin API resources in a
  database over a read-only file baseline (`lib.rs` `ConfigStoreMode`), may
  fit replicas better; the spike did not test it, so 2.3 decides.

The review-queue entries under "Spikes S1 and S2" list the architecture and
plan lines these change.
