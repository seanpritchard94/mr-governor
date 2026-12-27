# 0002. Spike S2: agentgateway's LLM listener and guardrail hooks

- **Status:** accepted (spike result; the review-queue entries under "Spikes S1 and S2" ask a human to confirm the design changes)
- **Date:** 2026-12-27
- **Spike code:** [`spikes/s2-agentgateway-llm/`](../../spikes/s2-agentgateway-llm/README.md); raw evidence in [`results/s2-results.json`](../../spikes/s2-agentgateway-llm/results/s2-results.json)
- **Feeds:** 2.1, 2.4, 3.2, 3.3, 3.4, 5.1, 6.1, 6.6, 6.7

## Context

Architecture sections 7.3, 7.4 and 7.6 lean on agentgateway's LLM side: the
same phase token on the LLM listener, model tiers limited by role, token and
cost limits per `sub` emitted by the policy compiler, a cost configuration
that matches the engine's model catalog, the `/v1/decisions` route for
decision models (Jev first), the guardrail webhook and MCP guardrail hook
that guard-service implements, an access log with each call's usage (the
`CallLog` source for model spend), and trace context across every hop.

Plan 0.2 asks S2 to confirm these in the pinned release. The spike ran the
same agentgateway as S1, **v1.8.1** pinned by digest (see
[ADR 0001](0001-spike-s1-agentgateway-mcp.md)), in Docker, with no real
provider: every upstream is a local mock.

- `mock_llm.py` (FastAPI) is an OpenAI-compatible provider with fixed usage
  (1000 input and 500 output tokens a call), TypeSafe's native
  `/v1/systemone` and OpenAI's `/v1/decisions`.
- `guard_webhook.py` (FastAPI) is guard-service's guardrail webhook.
- `guard_grpc.py` serves the MCP guardrail hook (gRPC `ExtMcp`) and an Envoy
  rate limit service (RLS) that keeps a USD budget per `sub`, both built
  from the proto files vendored from the release.
- `stub_mcp.py` (Python MCP SDK 2.4.1) is an MCP server with a safe tool, a
  risky tool and a tool whose description is poisoned.

`make_config.py` writes the gateway config and the cost catalog file, as
the 2.2 compiler would. `run_spike.py` runs every check below.

## Decision

**Use agentgateway's LLM listener as sections 7.3 and 7.4 describe, and
build guard-service on the two contracts below.** Every S2 question has a
yes, with three adjustments:

1. **USD budgets per `sub` need a rate limit service.** Local limits count
   requests or tokens only (USD budgets exist only on API keys). A
   `remoteRateLimit` descriptor keyed by `jwt.sub`, with
   `cost: int(llm.cost.total * 1000000.0)`, charges each call's catalog cost
   (in micro-dollars) after the response and checks the budget before each
   call. With serial calls a visit overruns by at most one call. The bound
   is looser in two cases. The charge is sent from a background task, so
   concurrent calls (or a next call that beats the charge) each pass the
   check. And a cost expression that fails to evaluate (for example
   `llm.cost.total` for a model with no price) drops the descriptor at
   debug level, so that call is never charged and the budget fails open.
   Token limits per `sub` work locally.
2. **The MCP guardrail hook has no tool filter of its own.** It receives
   every call to the methods it is configured for, so with `failClosed`
   guard-service becomes a hard dependency of every tool call and every
   listing in every run, with a default 10 s timeout (the processor's backend
   policies may override it; not tested). The compiler passes
   whether a tool is risky as CEL metadata in the lifecycle's `target/tool`
   form (`risky: mcp.tool.target + "/" + mcp.tool.name in [...]`), so
   guard-service passes the rest at once. The gateway drops a metadata key
   whose expression fails, so guard-service treats a missing `risky` as
   risky.
3. **The webhooks see text, not tool calls.** In both directions the
   webhook gets an assistant turn's text only: its tool-call arguments
   arrive as `""`, while the provider still receives them in full on the
   next turn. So G3's check of out-of-policy tool arguments, and G2's
   screening of secrets and PII that the model copies into a tool-call
   argument, both move to the MCP hook, which sees the arguments at call
   time. Section 7.6 already lists the MCP layer after the response guard
   for G3; for G2 this is new.

The LLM listener's config, abridged from the generated
`config/agentgateway.yaml`:

```yaml
config:
  modelCatalog:
  - file: /gateway/model-catalog.json   # written by the compiler; reloaded on change
llm:
  gateways: llm
  policies:
    jwtAuth: {mode: strict, issuer: https://engine.mrg.local, audiences: [llm-gateway], jwks: {url: https://jwks:8443/jwks.json}}
    localRateLimit:
    - {type: tokens, maxTokens: 4000, tokensPerFill: 4000, fillInterval: 8760h, key: jwt.sub}
    remoteRateLimit:
      host: guard-grpc:9000
      domain: mrg-llm-budget
      descriptors:
      - entries: [{key: sub, value: jwt.sub}]
        type: tokens
        cost: int(llm.cost.total * 1000000.0)
  models:
  - name: reasoning                      # the tier name the worker asks for
    provider: openai
    params: {baseUrl: http://mock-llm:8000/v1, apiKey: spike-not-a-real-key, model: gpt-mock-reasoning}
    authorization:
      rules: [{allow: 'jwt.role in ["ds.modeling.classification"]'}]
    guardrails:
      request:
      - webhook: {target: {host: guard-webhook:8000}, headers: {x-mrg-sub: jwt.sub, x-mrg-role: jwt.role}}
      response:
      - webhook: {target: {host: guard-webhook:8000}, headers: {x-mrg-sub: jwt.sub, x-mrg-role: jwt.role}}
  - name: jev-latest
    provider: typesafe
    params: {baseUrl: http://mock-llm:8000/v1, apiKey: spike-not-a-real-key}
mcp:
  policies:
    mcpGuardrails:
      processors:
      - kind: remote
        methods: {"tools/call": request, "tools/list": response}
        host: guard-grpc:9000
        metadata: {sub: jwt.sub, role: jwt.role, risky: 'mcp.tool.target + "/" + mcp.tool.name in ["ds-tools/drop_table"]'}
        failureMode: failClosed
```

## Questions, answers and evidence

Every row cites a check in `run_spike.py`, whose output is in
`results/s2-results.json` under the key given. Source paths are in the
agentgateway v1.8.1 repository, under `crates/` except `schema/` and
`examples/`.

| Question (plan 0.2) | Answer | Evidence |
|---|---|---|
| Is the `/v1/decisions` route there, with Jev translation? | **Yes** (native since v1.7.0). A Decisions request to a `provider: typesafe` model goes upstream as `POST /v1/systemone`: `input` becomes `state`, each question is keyed by its name, `predicate` becomes `noul`, a choice's options become `criteria`. The reply comes back in the Decisions shape (`answers[]` with `probability`, `choice`, `probabilities`, `confidence`) with usage, and the access log records `gen_ai.operation.name: decisions`, the tokens and the cost. To a `provider: openai` model the request goes upstream as `/v1/decisions` unchanged. Prompt guards do not run on decisions traffic. | `decisions_route` (`upstream_request_to_jev`, `client_response`, `access_log`). `llm/src/conversion/systemone.rs`, `llm/src/lib.rs` (`supports_prompt_guard`), release notes for v1.7.0. |
| What contract does the guardrail webhook use? | `POST <host>/request` with `{"body": {"messages": [{"role", "content"}]}}` before the model; `POST <host>/response` with `{"body": {"choices": [{"message": {"role", "content"}}]}}` after it. The reply is `{"action": ...}`: pass `{"reason"?}`, mask `{"body": {"messages"} or {"choices"}, "reason"?}`, or reject `{"body": "<text>", "status_code", "reason"?}`. Headers can be set from CEL on the original request (here `x-mrg-sub: jwt.sub`, `x-mrg-role: jwt.role`); `:path` can be overridden. System text arrives as role `system` and tool results as role `tool`; assistant tool-call arguments are dropped (content `""`). A mask is applied to what the provider receives, a reject returns the webhook's status and body to the client without calling the provider, and a response mask rewrites what the client receives. The access log records each verdict (`agw.ai.guardrails`). Defaults (source): `failClosed`, enforce. | `guardrail_webhook_contract` (`webhook_request_call`, `webhook_response_call`, `upstream_after_mask`, `reject_reply_to_client`: HTTP 403 `blocked by guard-service (G1)`, `reject_reached_provider: false`, `response_mask_reply_to_client`). `agentgateway/src/llm/policy/webhook.rs`; `llm/src/types/completions.rs` (`get_messages`, `to_webhook_choices`). |
| What contract does the MCP guardrail hook use? | gRPC `agentgateway.dev.ext_mcp.ExtMcp` (`mcpGuardrails`, `kind: remote`). `CheckRequest(McpRequest)` carries `service_names` (the backend), `method`, `metadata_context` (the CEL `metadata` map), `mcp_request` (the JSON-RPC params: the unprefixed tool name and its arguments) and the HTTP headers (the bearer token is already stripped). `mcp.tool.target` is set in the metadata context, so the qualified `risky` expression evaluated to `true` for `drop_table` and `false` for `get_stats`; a metadata expression that fails is skipped, not sent. It returns pass, mutated params, or an `AuthorizationError` with a reason; a refusal reaches the client as HTTP 200 with an `isError` tool result carrying the reason. `CheckResponse` gets the JSON-RPC result and may pass, rewrite or refuse it. Defaults (source): `failClosed`, 10 s timeout. A `kind: expression` processor (CEL) also exists. | `mcp_guardrail_hook` (`check_request_for_allowed_call`, `risky_metadata_by_tool`, `blocked_call_on_the_wire`). `protos/proto/ext_mcp.proto` (vendored in `mocks/proto/`), `agentgateway/src/mcp/guardrails/mod.rs`, `mcp/guardrails/client.rs` (`build_metadata`, `with_default_timeout`). |
| Can the MCP hook see `tools/list` responses? | **Yes.** With `methods: {"tools/list": response}` the hook gets the list once, merged across targets, and can rewrite it: the spike's hook dropped the tool with the poisoned description, and the client listed only `drop_table, get_stats`. | `mcp_guardrail_hook` (`check_response_for_tools_list`, `tools_list_seen_by_client`). Doc comment at the top of `mcp/guardrails/mod.rs`. |
| Does the LLM listener accept a JWT? | **Yes.** `llm.policies.jwtAuth` takes the same token and JWKS as the MCP listener; no token, a token for the MCP audience only, an expired token and a bad signature each get 401. A model's `authorization` rule limits tiers by role: `ds.cleaning` on `reasoning` gets HTTP 403 `{"error": {"code": "model_authorization_denied"}}`, `ds.modeling.classification` gets 200. The provider receives the provider key, never the phase token. | `llm_listener_jwt` (`cases`, `tier_authorization`); `decisions_route.upstream_request_to_jev.headers`. |
| Token limits keyed by `jwt.sub` | **Yes.** `localRateLimit` with `type: tokens` and `key: jwt.sub`. A call is admitted while the bucket is positive and charged its real usage when the response arrives: with 4000 tokens and 1500 a call, calls 1 to 3 pass (remaining 4000, 2500, 1000) and call 4 gets HTTP 429 `rate limit exceeded` with `retry-after`. A refreshed token with the same `sub` stays limited; another `sub` is unaffected. Decisions usage counts too (v1.7.0 release notes). The S1 caveats apply: buckets are per instance and reset on configuration reloads. | `token_limit_by_sub`. `examples/llm-keyed-rate-limit/config.yaml`. |
| Cost limits keyed by `jwt.sub` | **Yes, through a rate limit service.** There is no local USD limit; `apiKey.keys[].budgets` has USD budgets but is keyed by API key, not by a claim. `remoteRateLimit` with the descriptor above sends a check with `hits_addend: 0` before each call and the call's cost after it (6000 micro-dollars for a reasoning call), from a background task. With a $0.010 budget and the driver waiting for each charge, the third call got HTTP 429, refused by the rate limit service (the local token limit would still have admitted it). The service is not told the request's outcome, and a cost expression that fails drops the descriptor. The service is ours to run: Envoy's `ratelimit`, or a small engine-side service. | `cost_limit_by_sub` (`call_statuses: [200, 200, 429]`, `rate_limit_service_saw` with each answer's `overall_code`). `agentgateway/src/http/remoteratelimit.rs` (`amend_tokens` spawns the charge; `apply_token_amend` skips a failed cost), `http/localratelimit.rs` (`RateLimitType`), `schema/config.md` (`apiKey.keys[].budgets`). |
| Can it take its cost configuration from a file the policy compiler writes? | **Yes.** `config.modelCatalog[].file` loads a JSON catalog (`providers.<provider>.models.<provider model>.rates`, USD per million tokens) and reloads it when the file changes, with no config reload: raising the standard tier's input rate from 1 to 10 moved a call's cost from `0.0020` to `0.0110`, and the gateway logged the reload under 0.5 s after the write in every run (`reload_seen_after_seconds`, measured by polling `docker compose logs`, so an upper bound); restoring the file restored `0.0020`. Prices are looked up by provider and the model the provider served. The gateway also loads a built-in catalog alongside the file (its log reports 23 providers and 1143 models). | `cost_catalog_from_file`. `agentgateway/src/llm/catalog/mod.rs` (file watch, `project`). |
| Does its access log carry each call's token usage? | **Yes.** Every LLM call logs `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `agw.ai.usage.cost.total`, the requested tier (`agw.ai.original_model`) and provider model, `jwt.sub`, the guardrail verdicts and the trace id, on stdout and as an OTLP log record. CEL fields such as `llm.inputTokens` and `llm.cost.total` can be added. The plan's fallback (reading usage from OTLP spans) is not needed. | `access_log_token_usage` (`stdout_line`, `otlp_log_record_attributes`). |
| Is the trace context propagated? | **Yes.** With `frontendPolicies.tracing` set, an incoming W3C `traceparent` is continued. The provider, both webhook calls and the MCP server receive the caller's trace id with a gateway span as parent, and the gateway exports its spans (`POST /v1/chat/completions` with `Guardrail`, `RateLimit` and the upstream call beneath it; `tools/call` with `Guardrail` and `tools/call ds-tools_get_stats`) over OTLP under that trace. | `trace_propagation`. |

## Consequences

- **3.3** configures the LLM listener as above: `jwtAuth`, one model entry
  per tier with an `authorization` rule from the lifecycle's tier grants,
  a token limit per `sub`, and the decisions route. The worker asks for a
  tier name, and the gateway maps it to the provider model.
- **3.2 and 2.2** emit `model-catalog.json` from the engine's model catalog,
  with an entry for every provider model the gateway binds, so no built-in
  price is used by accident. The per-PR policy suite checks that the
  gateway's metered cost matches the engine's preflight price.
- **USD budgets** need a rate limit service. Decide in 3.3 between Envoy's
  `ratelimit` (with Redis) and an engine-side service, which could share the
  `CallLog` tally. Its bound is one call per concurrent call in flight, and
  it fails open for an unpriced model, so 3.2's "every bound model is
  priced" check matters for the budget too. `remoteRateLimit.failureMode`
  defaults to `failClosed` (HTTP 500 when the service fails), which makes
  the service a hard dependency of every LLM and decisions call; 3.3
  chooses the mode and runs the service highly available
  (`schema/config.md`). Until then 2.1's refresh check
  on `CallLog` usage is the binding control, with the one-token-lifetime
  overspend bound.
- **6.1** builds guard-service on the webhook contract and the `ExtMcp` gRPC
  contract (generate stubs from the vendored protos). Provenance (section
  7.6) can use the `x-mrg-sub` header set from `jwt.sub`. Items arrive as
  role and text, with no ids, which matters for the verdict cache's
  granularity (open review finding 5).
- **6.6** can compare every `tools/list` response at the hook, the option
  plan 6.6 names, instead of only at the start of each visit.
- **6.1 and 6.7** run guard-service as a highly available, low-latency
  service: with the hook on every `tools/call` and `tools/list`, a
  guard-service outage stops every run, not just risky calls. 6.7 has the
  compiler emit the `risky` expression from the lifecycle's qualified tool
  names, and guard-service treats a missing flag as risky.
- **G2 for tool-call arguments** (6.1) runs at the MCP hook, not the
  request webhook, which never sees them.
- **5.1** can call Jev through the gateway's `/v1/decisions` route; spike S4
  still picks the endpoint and measures latency and refusals.
- **3.4** needs no extra work at the gateway: it continues the caller's
  trace and exports its own spans.
