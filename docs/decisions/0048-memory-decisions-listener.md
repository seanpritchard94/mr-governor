# 0048. Memory triage in the compose stack: a memory-decisions listener and memory-service's own token

- **Status:** accepted (the person chose the listener on the memory network over the alternatives below, 2026-12-31)
- **Date:** 2026-12-31
- **Code:** [`infra/agentgateway`](../../infra/agentgateway/README.md) (`config.yaml`, `render-config.sh`), [`infra/compose`](../../infra/compose/README.md) (`compose.yaml`, `init.sh`, `live.override.yaml`), [`services/engine`](../../services/engine/README.md) (`decision_tokens.py`, `settings.py`, `wiring.py`), [`adapters/gateway-agentgateway`](../../adapters/gateway-agentgateway/README.md) (`access_log.py`)
- **Builds on:** [0012](0012-network-isolation.md) (listeners bound to fixed addresses), [0023](0023-memory-triage.md) (memory triage), [0024](0024-llm-listener.md) (decision callers need a token), [0040](0040-memory-service.md) (memory-service's networks)

## Context

Record 0023 built memory triage but left it off in the compose stack. memory-service is on the internal `memory`, `memory-guard` and `mem0-store` networks, and the gateway bound no listener on any of them: its MCP and LLM listeners are on the control network, and its decisions listener (plan 6.4) is on the guard network. memory-service had no token either. Since 3.3, every call on a listener that serves the LLM routes needs a token the engine signed for the `llm-gateway` audience whose `models` claim names the model. `GOVERNOR_DECISION_TOKENS` minted one for a single caller, guard-service.

## Decision

1. **A fourth listener, `memory-decisions` (6443), on the gateway's fixed address on the `memory` network.** The `memory` network gets a fixed subnet (`MRG_MEMORY_NET_PREFIX`, default `10.231.2`, gateway `.10`), and `render-config.sh` fills in `@MEMORY_IP@`. The listener is added to `llm.gateways`, so it serves the same LLM routes and policies as `llm` and `decisions`, token checks included, and none of the MCP routes. Only the engine, the gateway and memory-service are on `memory`, so no worker or tool server reaches it. The compose isolation test checks this: memory-service reaches 6443 on that address and no other gateway port, while the worker, guard-service and tool servers do not reach 6443.
2. **The engine mints a token per decision caller.** `GOVERNOR_DECISION_TOKENS` is a list of callers, and a single object is still read as a list of one. Each caller and each path may appear once, and each caller gets its own writer. memory-service's token (`sub` `memory-service/decisions`, models `jev-1.16.0`) goes to a volume of its own, `memory-decision-token`, so neither caller can read the other's. On every `up`, init clears an expired token from both volumes, as it already did for guard-service's.
3. **The access log reads the new listener's calls as model calls.** `LLM_LISTENERS` gains `memory-decisions`, so triage's calls reach the engine's call log. Without it they would have been dropped from the audit record. The existing unit test keeps the set equal to `llm.gateways`.
4. **Triage is on in the live stack only, in advisory mode, with Jev alone.** The mock provider serves no decision model, so in the mock stack triage could only fail. Advisory is the most the core's provisional records allow (enforce does not start on them), and an advisory triage never drops an item. No judge is wired: a judge would call a chat model, whose routes go through guard-service's webhook, and that path for a decision caller has not been designed.

## Alternatives not taken

- **Put memory-service on the guard network and reuse 5443.** Fewer changes, but memory-service would then reach guard-service's webhook and MCP hook ports and the engine's address on that network, and G5 was given a network of its own (`memory-guard`) precisely so memory-service would not join `guard`.
- **Triage in the engine before the outbox.** The engine already reaches the LLM listener, but the reference architecture (7.3) and record 0023 put triage in memory-service, after G5's redaction and classifier, so this would change what triage sees.

## Consequences

- A missing token makes a triage call raise `DecisionRequestError` (the change after record 0024), and record 0023 refuses the write for any such error, in every mode. So until the engine's first token write, a delivery is an error and the outbox retries it. Only the engine writes memories, and its writer starts with it, so that window is short.
- Triage's Jev calls are in the call log under `memory-service/decisions` but count against no run's budget, and `MRG_LIVE_MAX_USD` does not see them, exactly as for guard-service's classifier. They are bounded by the gateway's per-token rate limit (30 calls per `jti`, a new one every 5 s) and by how many facts the engine's outbox delivers; only the engine can write memories, so no agent can drive them.
- Three fixed subnets are now needed on the host, not two (getting-started guide, troubleshooting).
- Proof: the gateway render test checks the listener's address and routes; the compose isolation test checks the new paths, and a compose test shows memory-service reaching the listener over TLS and getting a 401 without a token; the live smoke test asserts that triage's Jev calls appear in the gateway's log under memory-service's subject.
