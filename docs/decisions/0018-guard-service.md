# 0018. guard-service: chains, provenance, and what each agentgateway hook sees

- **Status:** accepted (made without a human in the loop; the review queue's "Phase 6.1" section lists each judgment call)
- **Date:** 2026-12-28
- **Code:** [`services/guard-service`](../../services/guard-service/README.md), `governor_core.guard_chain`, `governor_core.engine.provenance`
- **Builds on:** [0002](0002-spike-s2-agentgateway-llm.md) (the webhook and `ExtMcp` contracts), [0012](0012-network-isolation.md) (networks), [0017](0017-llm-judge-and-fallback-chain.md) (the decision fallback chain)

## Context

Plan 6.1 asks for a service that hosts the `GuardChain`, implements agentgateway's guardrail webhook and MCP guardrail hook, caches verdicts per guard point and guard identity, takes provenance from the engine, gives each request a latency budget, and fails closed. Open review findings 3, 4, 5 and 7 (and spike S2's finding 6) are left to it.

Spike S2 used OpenAI's wire. The stack's worker speaks Anthropic's Messages API through the gateway, so this subphase ran guard-service behind the pinned agentgateway (v1.8.1) on both wires (`services/guard-service/tests/gateway/`), and read the webhook and message code in that release.

## Decision

1. **The chain is in the core** (`governor_core.guard_chain`), so memory-service (G5) and the engine (G6) can build one too. Links run in order. Mode applies when a verdict is acted on: a shadow verdict is recorded, an enforced block ends the chain, an enforced redaction feeds the later links. A link that raises, overruns its timeout or the chain's budget, or returns no verdict blocks. There is no empty chain.
2. **Verdict cache key:** guard point, link name, version, calibration record and the hash of the content that link saw. Only successful verdicts are cached, raw (before mode), so promotion re-screens nothing.
3. **On the Anthropic wire the request webhook never sees tool results.** agentgateway builds the webhook's messages from text blocks only (`get_messages_helper`; a `tool_result` block is an unknown part), so `tool_result` content does not reach `/request`, while it does on OpenAI's wire (`role: tool`). Shown by `test_the_anthropic_request_webhook_sees_text_but_not_tool_results` and `test_the_openai_request_webhook_sees_tool_results`. So **G1 for tool results runs at the MCP hook** (`tools/call` responses, which every result passes on either wire), and memory recalls with them, since memory is an MCP tool. The request webhook still screens system and user text (README text, primed memory, directives' model-written parts) at G1.
4. **The webhook never masks.** In v1.8.1 a mask replaces the provider request with the webhook's plain role and text pairs (`set_messages`), which drops tool calls, tool results and cache marks. An enforced redaction at G1, G2 or G3 therefore rejects (HTTP 403). The MCP hook redacts in place: it sees the structured arguments and results and rewrites only the strings a guard redacted.
5. **G2 for tool arguments runs at the MCP hook** (record 0002): every string argument of every `tools/call` is screened at G2. G4 screens risky calls (the tool's name and arguments), and a call with no `risky` metadata counts as risky (finding 6).
6. **Provenance** (findings 3 and 5): the engine registers each visit's `INSTRUCTION` section texts under the visit's `sub` (`PUT /v1/provenance`) and releases them when the visit ends. guard-service cuts them out of every turn except the assistant's, wherever they appear, and splits what is left at the cuts, so each fragment is an item for the cache. Sections under 32 characters are not registered. A failed registration only means more screening, so the engine logs it and carries on.
7. **Assistant turns** (finding 4): the response webhook records the hash of each answer it let through, by `sub`; the request webhook skips G1 only for assistant text recorded for the same `sub`. G2 still screens it.
8. **`sub`** comes from the `x-mrg-sub` header, which the gateway sets from `jwt.sub` (a failed expression removes the header, so a worker cannot supply one), and from the MCP hook's CEL metadata. No other header is read or logged; the gateway forwards the client's headers to the webhook.
9. **Network** (record 0012): an internal `guard` network holds guard-service, the gateway and the engine. The worker, tool servers, the mock provider and Phoenix cannot reach it. The gateway's listeners stay on the control address, so it serves nothing there.
10. **Decision seam for 6.3:** with `GOVERNOR_DECISIONS` set, the composition root builds 5.2's fallback chain (primary, then judge), failing closed, and passes it to `register_in_tree_guards`, where 6.3's guards are registered.

## Consequences

- 6.4 turns the gateway's hooks on: the webhook on every model's `guardrails` with `headers: {x-mrg-sub: jwt.sub}` and `backendTLS` for `guard-service`, and an `mcpGuardrails` remote processor with `methods: {"tools/call": full}`, `metadata: {sub: jwt.sub, risky: ...}`, `failureMode: failClosed`. With the hook on, guard-service is a hard dependency of every tool call, so it must be highly available. Until 6.2 configures chains, the compose stack's guard-service refuses every screening request, which is why the gateway does not call it yet.
- G2 PII redaction on model requests (6.2's Presidio at G2) can only reject on the webhook, not mask. Masking needs a gateway that keeps structure, or the worker's runtime redacting before it sends (a convenience only).
- On the Anthropic wire G1 depends on the MCP hook for tool results. A tool result that reaches the model another way (the runtime quoting it in a text block) is screened as text by the webhook.
- The verdict cache is in memory and per instance: a second replica screens again. A shared cache is a `VerdictCache` adapter.
- The engine-side registration is authenticated only by the network. If guard-service ever joins a network the worker is on, registration needs the engine token.
