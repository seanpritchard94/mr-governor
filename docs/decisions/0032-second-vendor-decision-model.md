# 0032. A second vendor's decision model: Gemini Decision 2 through OpenRouter

**Status:** Accepted (made without a human in the loop; the review queue's "Phase 5.7 (second vendor)" section lists each judgment call) · **Date:** 2026-12-28 · **Subphase:** 5.7 · **Builds on:** [0004](0004-spike-s4-decision-model.md), [0015](0015-decisions-api-adapter.md), [0018](0018-decision-policies-and-calibration.md), [0024](0024-llm-listener.md) (3.3, unmerged), [0025](0025-second-decision-binding.md) (unmerged)

## Context

Plan 5.7 asks to bind a second *vendor's* decision model. Record 0025 bound a second Jev version, `jev-1.14.0`, and left the second vendor open (review queue 5.7, item 2) because no other vendor's key could be used. The user then approved spending `OPENROUTER_API_KEY` on it, capped at $2.00. OpenRouter's Decisions API (`POST https://openrouter.ai/api/v1/decisions`, read 2026-12-28) takes the SystemOne shape (`state` and a map of typed questions, `predicate` an alias of `noul`) and serves decision models from many vendors (its `/api/v1/models?output_modalities=decisions` listing has about fifty).

What a candidate had to meet: a vendor other than TypeSafe; an answer plus a calibratable score for the core's three questions, which are all predicates (`noul`, a probability); an exact, non-alias id; a published price.

| Candidate (OpenRouter id) | Vendor | Input, per million tokens | Notes |
|---------------------------|--------|---------------------------|-------|
| `google/gemini-decision-2` | Google | $0.10 (Vertex or AI Studio, no markup) | `noul`, `choice`, `score`; the successor to Gemini Decision 1 |
| `microsoft/microsoft-decision-1.1` | Microsoft | $0.042 (Azure) | describes its probability as calibrated |
| `liquid/d1.3` | Liquid | $0.02 | omnimodal, extraction as well |
| `perplexity/pplx-decider-v1.3` | Perplexity | free variant listed | |

## Decision

1. **Bind Google's Gemini Decision 2** as `gemini-decision-2`. It answers every type the core asks, from a major vendor whose decision models agentgateway already knows natively elsewhere, and the cost is negligible at this volume (about $0.00003 a transition-check call, as measured (20,850 input tokens over 64 calls)). The others would serve as well; none was tried.
2. **The gateway route is configuration** (`infra/decisions/gateway.yaml`). agentgateway v1.8.1 has no OpenRouter preset for decisions, so the route is a custom provider declaring the `systemOne` format with the path `/api/v1/decisions` (a configured path is used verbatim, read in v1.8.1's `crates/agentgateway/src/llm/mod.rs`), `baseUrl: https://openrouter.ai`, `params.model: google/gemini-decision-2` and `providerOverride: openai`, the provider the compiled cost catalog prices OpenRouter under (3.3). The gateway translates `/v1/decisions` to SystemOne and back exactly as for Jev; the key stays in the gateway's environment.
3. **The id has no slash.** The route is named `gemini-decision-2` and sends OpenRouter's id upstream, because the id names calibration record files (`<question>__<model>.yaml`), and a slash would put the file in a subdirectory the loader does not read. Changing the file naming would be a core change.
4. **The catalog entry** (`infra/decisions/model-catalog.yaml`, still a full copy of the core's default plus deployment models) prices it at $0.10 per million input tokens, output free, from OpenRouter's model page and its models listing. The web-search fee on that page ($0.014 a request) applies only to a request that turns web search on, which none does.
5. **One adapter, no core change: `decisions-keys`.** Gemini Decision 2 answers HTTP 400 to a question key with a dot ("question keys are 1 to 64 characters of `[A-Za-z0-9_-]`"), and every mr-governor question name has one (`transition.justified`). `adapters/decisions-keys` is a Decorator over any `governor.decisions` adapter, built by name from the selection: it asks under `transition_justified` and returns the answers under the question's own name. It changes nothing else in the question, passes the `DecisionClient` contract suite (around a fake that refuses dotted keys), and is selected by configuration, so switching between Jev and Gemini is still configuration only. Alternatives not taken: renaming the core's questions (a core change that moves every record and span name); sending safe keys from `decisions-api` itself (changes the wire Jev's records were fitted on, for every binding); an agentgateway request transformation (untested, and it would hide the rename in gateway config).
6. **Records fitted live** with `mrg decisions calibrate` on the core's labelled sets, through agentgateway v1.8.1 on loopback (64 calls, 20,850 input tokens). Gemini separated every set, so each band is one threshold. Its thresholds (on risk) differ by question: well above Jev's on the two transition questions, so there its probabilities run lower for the same evidence, and below both Jev versions' on the memory question:

| Question | jev-1.16.0 | jev-1.14.0 | gemini-decision-2 |
|----------|------------|------------|-------------------|
| `transition.justified@v1` | 0.485 | 0.505 | 0.698 |
| `transition.directive-applied@v1` | 0.29 | 0.175 | 0.369 |
| `memory.durable-specific@v1` | 0.6 | 0.65 | 0.544 |

## Consequences

- **Live proof (2026-12-28):** the 5.5 live transition-check test runs on three bindings against the same loopback gateway, an in-process example run each; the Gemini binding twice. Every phase span carries a verdict, and every `decision.<use>` span names the bound model and its own record. The models disagree on the first Collect visit, which noted one fact of two and claimed success: Jev 1.16.0 flagged it (risk 0.75), Jev 1.14.0 flagged it (0.96), Gemini scored it 0.53, under its threshold of 0.70, and passed it. Single samples, provisional records: what it shows is that the record and the model, chosen by configuration, decide the reading.
- **The answering model is a dated snapshot.** OpenRouter answers `google/gemini-decision-2-20261215` for `google/gemini-decision-2`. The id is OpenRouter's exact one (aliases there start with `~`), but Google may move the snapshot under it. The adapter records the answering model on the `DECISION` span, so a change is visible; a check that stops a use when the answering model differs from the record's is a follow-up.
- **A refusal still fails the request.** OpenRouter can answer `refusal` per question, which v1.8.1's SystemOne parser does not know, so the gateway returns its 502 and the call takes the fallback (record 0004). None was seen in 75 answered calls.
- **The compose stack does not route it.** `infra/agentgateway/models/live.yaml` and the compiled cost catalog (from the core's default) do not list it, and the transition check is not on in the stack yet. Adding both is configuration once a deployment wants it.
- **Spend:** 1 probe, 3 refused requests (HTTP 400, unbilled), 64 fitting calls and 10 live calls on OpenRouter (about $0.0025 at the catalog price; OpenRouter's key usage rose $0.0021), plus 10 Jev calls. Logged in the shared ledger.
- **Nothing blocks on it.** Its records are provisional, so it can serve advisory and shadow uses only.
