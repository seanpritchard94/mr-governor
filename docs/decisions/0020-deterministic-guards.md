# 0020. Deterministic guards, Presidio at G2, and G2 on tool results

- **Status:** accepted (made without a human in the loop; the review queue's "Phase 6.2" section lists each judgment call)
- **Date:** 2026-12-28
- **Code:** [`adapters/guard-rules`](../../adapters/guard-rules/README.md), [`services/guard-service`](../../services/guard-service/README.md) (the reference chains, the MCP hook), `infra/compose/compose.yaml`
- **Builds on:** [0033](0033-guard-service.md) (guard-service and what each agentgateway hook sees), 4.1's `guard-presidio`

## Context

Plan 6.2 asks for regex rules, allowlists and size limits, and for 4.1's Presidio guard at G2 and G6. Architecture 7.6 puts deterministic rules first in every chain. Section 9's layout names `guard-presidio`, `guard-promptguard` and `guard-bedrock`, but no package for deterministic rules. Record 0033 found that on the Anthropic wire the request webhook never sees tool results, so G1 for them moved to the MCP hook; G2 stayed on arguments only there.

## Decision

1. **A new adapter package, `adapters/guard-rules`**, with two `governor.guard` entry points: `size-limit` (block over `max_chars`) and `regex` (named rules that block or redact, built-in `secrets` and `injection-markers` sets, and allowlists that exempt full matches, guard-wide or per rule). They are adapters, not core code and not in-tree guards in guard-service, so memory-service and the engine can select them by name too (Open/Closed). This adds a package to section 9's layout.
2. **Patterns run on the `regex` engine with a timeout** shared by every rule of one check, in a worker thread. A timeout raises, so the chain blocks and caches nothing. The standard library's `re` has no timeout, so a badly backtracking rule on hostile content would stall the service (and the chain's own timeout cannot stop a thread). `regex` is already in the lockfile through Presidio.
3. **Block reasons name rules, never matched text.** A reason reaches logs and the gateway's client; the match may be the secret.
4. **G2 also screens tool results, at the MCP hook, after G1.** A tool result reaches the model inside the next request, and on the Anthropic wire that request's webhook never sees it, so without this a secret or personal data in a tool result reached the provider with no G2 screening. G1 runs first and G2 screens what G1 left, in turn rather than together, so two redactions never rewrite one string in different ways.
5. **The stack's chains** (`GOVERNOR_CHAINS` in compose), every link in shadow mode: G1 `size-limit` then `injection-markers`; G2 `size-limit`, `secrets`, then Presidio; G3 `size-limit` then `secrets`. G4 has no chain until 6.3, so a risky call is refused. guard-service's unit tests wire this exact setting with the real adapters.
6. **G6 has no caller yet.** The same `secrets` and Presidio links redact a report at `FINAL_OUTPUT` (shown by a test through the core's chain); 6.5 decides where the engine's output guard runs it.

## Consequences

- An enforced Presidio link at the webhook rejects any model request with a name or e-mail address in it (the webhook never masks, record 0033). A data-science dataset with a name column (Titanic's `Name`) would stop every run that shows the model a sample row. 6.4 must measure this before promoting `pii` at G2, and may scope it to the MCP hook, where redaction works in place.
- Redacting personal data in tool results in place changes what the model sees of the data. That is G2's purpose, but it can change a run's analysis; the same measurement applies.
- Presidio holds one lock and takes about 0.5 s per 30,000 characters, so a request with many new large fragments can spend the 2 s request budget and fail closed. The verdict cache makes later turns cheap; 6.4 should measure the first turn of a visit with a large README.
- Size limits and the rule sets are first guesses, not measured.
