# 0004. Spike S4: decision model access

**Status:** Provisional, needs a key to finish · **Date:** 2026-12-27 · **Spike:** S4 (plan 0.2) · **Feeds:** 5.1, and through it 5.4, 5.7 and 6.3

## Context

Architecture section 7.3 puts decision models behind the `DecisionClient` port. The reference adapter, `DecisionsApiClient`, calls the Decisions API on the LLM gateway's `/v1/decisions` route, and section 11 makes TypeSafe's Jev the first binding. Spike S4 asks which endpoint we use for Jev (TypeSafe, OpenRouter or AIMLAPI), how fast it answers a guard-sized input, how it refuses, and what it costs.

This record is desk research. There were no API keys, and creating accounts or entering credentials was out of scope. Every figure below comes from the providers' public documentation, pricing pages and status pages, or from independent benchmarks, all read on 2026-12-27. None of it is our own measurement. The [latency script](../../spikes/s4-decision-model/README.md) is ready for a human to run once a key exists (see [To finish](#to-finish)).

A guard-sized input is 1,000 to 2,000 tokens: one new item (a README excerpt, a tool result, a memory write) plus one or two questions, as section 7.3 tells guards to send.

## Two request shapes

The word "decisions" in a path does not say which body an endpoint takes. Two shapes are in use:

| | OpenAI Decisions | SystemOne (TypeSafe's native API) |
|---|---|---|
| Content field | `input` (string or messages) | `state` (string, object or array) |
| Questions | a list, each with a `name` | a map keyed by name |
| Yes/no type | `predicate`, answered with `probability` | `noul`, answered with `noul` |
| Refusal | the API can return one | no refusal answer type |
| Served by | OpenAI, agentgateway's `/v1/decisions` route | TypeSafe `/v1/systemone`, OpenRouter `/api/v1/systemone`, and (in a SystemOne-style variant) OpenRouter's and AIMLAPI's `/v1/decisions` |

agentgateway's `typesafe` preset accepts the OpenAI shape on `/v1/decisions`, translates it to SystemOne, and translates the answer back. So the shape the `DecisionsApiClient` speaks (OpenAI Decisions, to agentgateway) differs from the shape any of the three providers speaks natively.

## Options compared

| | TypeSafe direct | OpenRouter | AIMLAPI |
|---|---|---|---|
| **Endpoint** | `POST https://api.typesafe.ai/v1/systemone`; `api.us.typesafe.ai` keeps processing in the US | `POST https://openrouter.ai/api/v1/decisions`, plus `/api/v1/systemone`, an alias for TypeSafe SDK users | `POST https://api.aimlapi.com/v1/decisions` |
| **API shape** | SystemOne | Its own Decisions schema, which is SystemOne-style (`state` plus a question map, with `predicate` accepted as an alias of `noul`) and adds extraction types. Not the OpenAI shape | SystemOne-style for Jev. The OpenAI shape only for OpenAI's model; the wrong shape returns 400 |
| **Authentication** | `Authorization: Bearer` with a TypeSafe key | `Authorization: Bearer` with an OpenRouter key. No TypeSafe account needed | `Authorization: Bearer` with an AIMLAPI key |
| **Jev versions** | `jev-1.16.0` (2026-12-16, the first long-term-support release: 24 months, at least 12 months' notice before retirement), `jev-1.14.0`, `jev-1.13.0`. Aliases `jev-latest` (now 1.14) and `jev-preview` (1.16) | `typesafe/jev-1.16`, `jev-1.14`, `jev-1.13`, alias `~typesafe/jev-latest` | `typesafe/jev` (floating), `jev-1.14`, `jev-1.13`. The docs read on 2026-12-27 list no 1.16 |
| **agentgateway fit** | A built-in `typesafe` preset: default URL `https://api.typesafe.ai/v1`, SystemOne format, translates Decisions requests. This is the path section 7.3 describes | The `openrouter` preset is documented for chat only. Decisions would need a custom provider declaring the `systemOne` format with `baseUrl: https://openrouter.ai/api/v1` (agentgateway appends `/systemone`). Untested | Poor. A custom `decisions` provider sends the OpenAI shape, which AIMLAPI rejects for Jev; a `systemOne` provider appends `/systemone`, which AIMLAPI does not document. Only passthrough would work, which skips translation and possibly token accounting |
| **Published latency** | None in TypeSafe's docs, which say only that Jev slows as requests grow | None. Its endpoint statistics for Jev show no latency or throughput data. It adds an edge hop that it does not quantify | "Well under a second"; a sample response shows 96 ms; the model page repeats a vendor figure of 70 to 500 ms |
| **Refusals** | Not documented at all. SystemOne has no refusal answer | A per-question `refusal` answer ("provider declined"); the other questions in the request are still answered | Not documented. The docs note that image assets can be refused when a request reaches a "fallback provider" |
| **Errors** | 400 (including `max_tokens_exceeded`), 401, 413 (body over 32 MiB), 415, 422, 429 (rate limit), 529 (overloaded). TypeSafe advises retrying 429 and 529 with backoff | 400, 401, 402 (no credit), 403, 404, 413, 429, 500, 502, 503, 524 (edge timeout), 529. Failed requests are not billed | Only 200 is documented |
| **Price (list)** | $0.042 per million input tokens; output free. US-only endpoint 1.1x. Jev 1.16 is $0.021 until 2026-12-31 | Same as TypeSafe, passed through without markup, plus a 5.5% fee on credit purchases (minimum $0.80) | $0.042 per million on the model page. The docs' sample response (406 tokens for $0.0000225) implies about $0.055, and one tracker lists $0.0578. Unverified |
| **Per guard call, 1k / 2k tokens** | $0.000042 / $0.000084 (US-only: $0.000046 / $0.000092) | $0.000044 / $0.000089 including the credit fee | $0.000042 / $0.000084 at the listed rate, up to $0.000058 / $0.000116 at the implied one |
| **Data retention** | DPA: no training on customer data without consent; input is in "temporary storage" with no fixed period; deletion within 30 days of instruction after termination. Zero data retention for enterprise customers, on request. Subprocessors listed at trust.typesafe.ai | Does not store prompts or responses unless you opt in; stores metadata (token counts, latency). Zero data retention can be required per account or per request (`"provider": {"zdr": true}`), and Jev has a ZDR endpoint at the same price. TypeSafe still processes the request | The privacy policy covers the website. Nothing on API request retention or training. Requests may reach fallback providers |
| **Availability** | Status page: all components operational, uptime figures from 99.945% to 100% (periods unlabelled). Incidents: 2026-10-30 overload (1 h 15 min degraded), 2026-11-25 outage (3 min down), 2026-12-17 jev-1.16 degradation (1 h 10 min). Rate limits are per organization, shown in the console | 100% uptime over the last 30 minutes and day at the time of reading. TypeSafe is Jev's only provider, so OpenRouter adds no failover for Jev. One key also reaches other vendors' decision models (Liquid, HeyGen, Cloudflare, Gemini) | A status page at status.aimlapi.com; no figures read |

### Latency on a guard-sized input

No provider publishes a latency figure for Jev that we can rely on. Independent measurements, all against TypeSafe directly at concurrency 1:

| Source | Input per call | Calls | p50 | p95 | Max | Errors |
|--------|----------------|-------|-----|-----|-----|--------|
| LiteLLM's benchmark (jev-1.13) | about 765 tokens | 240 | 127 ms | 231 ms | 401 ms | 0 |
| themsquared/jev-benchmark (`jev-latest`) | about 413 tokens | 60 | 422 ms | 542 ms | | 0 (one transient failure during development) |
| themsquared/jev-benchmark (`jev-preview`) | about 413 tokens | 60 | 379 ms | 484 ms | | 0 |

A figure of 70 to 500 ms per call also circulates; AIMLAPI attributes it to the vendor, and we could not find its method. The spread between the two benchmarks is probably mostly network and region, which neither controls. Both used inputs smaller than a guard-sized one (413 to 765 tokens against 1,000 to 2,000), and TypeSafe says Jev slows as inputs grow, so our provisional expectation for a 1,500-token guard call, a p50 of 150 to 450 ms from the client plus agentgateway's hop, is an extrapolation and may be low. Only the keyed run answers the question as the plan asks it. Guard inputs stay in Jev's default mode: TypeSafe's default limits are 64k tokens per request and 32k per question, and OpenRouter says only text over about 32,000 bytes (roughly 8,000 tokens) runs in the slower long-context mode.

## Decision (provisional)

Use **TypeSafe directly, through agentgateway's `typesafe` preset**, and bind the exact version `jev-1.16.0`. Use the default endpoint `api.typesafe.ai`, unless data residency requires `api.us.typesafe.ai` (1.1x price).

Reasons:

1. **It is the only option agentgateway supports as documented.** Section 7.3 sends all decision traffic through the LLM gateway's `/v1/decisions` route, for one authentication, routing and token-accounting path. Only TypeSafe has a preset that translates that route.
2. **It is the cheapest and shortest path.** There is no credit fee and no extra hop. Even the dearest figure in the table (AIMLAPI's implied rate at 2,000 tokens) is about $0.00012 per guard call, so price is not what decides it.
3. **Its data terms are the clearest.** The DPA rules out training, the US endpoint locks the processing region, and zero data retention is available to enterprise customers.
4. **Jev 1.16 has long-term support.** Calibration records are per (question version, model) pair (section 7.3), so a model that stays fixed for 24 months keeps its calibration valid for longer.

**Fallback: OpenRouter with zero data retention**, if a TypeSafe account cannot be had, or if zero data retention is required without an enterprise contract. It needs a custom agentgateway provider declaring the `systemOne` format, and the spike must first confirm how agentgateway translates OpenRouter's `refusal` answer, which native SystemOne does not have.

**Rejected: AIMLAPI.** Its `/v1/decisions` route takes a SystemOne-style body, so agentgateway can neither translate to it nor pass the OpenAI shape through. Its data terms are not stated, requests may reach fallback providers, and its price is inconsistent across its own pages.

```mermaid
flowchart LR
  C["guard-service or engine<br/>DecisionsApiClient"] -->|"POST /v1/decisions<br/>OpenAI Decisions shape, phase token"| AG["agentgateway<br/>typesafe preset"]
  AG -->|"POST /v1/systemone<br/>SystemOne shape, TypeSafe key"| TS["api.typesafe.ai<br/>jev-1.16.0"]
  S["spike latency.py"] -.->|"S4_SHAPE=decisions"| AG
  S -.->|"S4_SHAPE=systemone"| TS
```

## Consequences

- **5.1, the `decisions-api` adapter:**
  - It speaks only the OpenAI Decisions shape, to agentgateway, and never SystemOne.
  - **A 502 needs its body read.** Architecture section 7.3 (Caveats) and plan 5.1 both count agentgateway's 502 on a refused translation as `Refused`, but a 502 also means an upstream failure. Proposal: a refusal becomes `Refused` and gets the action on refusal that the use's `DecisionPolicy` sets (section 7.3, plan 5.4), which may escalate to the LLM judge or apply the fail mode, without counting against the circuit breaker. An upstream failure counts against the breaker and goes down the fallback chain for failures (section 7.3, plan 5.2). This changes that caveat and plan 5.1. Both are left as written until the keyed run captures the 502 body (and headers) that tell the two apart, which agentgateway does not document.
  - **A refusal fails the whole request through the translation**, so every question in it loses its answer. Put questions in one request only if their uses share both the action on refusal and the fail mode (G1 and G3 both fail closed, so they can if their `DecisionPolicy` treats refusals alike).
  - Record the `model` field of each response on the `DECISION` span. TypeSafe returns the model that answered, which can differ from the name sent.
  - **Timeouts.** Provisional: 1 s per call on guard paths (the worst figure above is a 542 ms p95), to be replaced by the measured p99 plus margin. Because the published figures come from smaller inputs, do not adopt it before this record is accepted.
  - **No retries in the adapter.** Sections 7.4 and 8 put retries, failover and rate limits at the gateway, so the adapter only times out, counts failures for its circuit breaker and falls back. TypeSafe's advice to retry 429 and 529 applies to agentgateway's configuration, not to the client.
- **5.4, calibration:** bind exact versions such as `jev-1.16.0`, never `jev-latest` or `jev-preview`. An alias can move under a calibration record without any configuration change. The startup check should reject aliases for any use that has a calibration record.
- **5.7, second binding:** agentgateway translates natively for OpenAI's and Gemini's decision models, and OpenRouter lists several more. S4 does not choose among them.
- **6.3, classifier guards:** guard inputs are well inside Jev's default mode. Section 7.3's rule to send the relevant excerpt rather than a whole transcript stands, because inputs beyond the default limits need the long-context header and run slower and less accurately.
- **Cost:** at 2,000 tokens a call, a million guard calls cost about $84 at TypeSafe's standard rate. Any budget concern is the LLM judge in the fallback chain, not Jev.
- **Accounts:** one TypeSafe organization, with its key held by agentgateway only (section 7.4), never by a worker.
- **What this record does not settle.** It merges provisional. Its open measurements (latency on guard-sized inputs, the refusal and 502 shapes) could still change the decision, for example to the OpenRouter fallback. Whether Phase 0 may exit with S4 provisional is a call for the user (review queue). Either way, the record must be accepted before 5.1 freezes its timeouts or its 502 mapping.

## To finish

A human must do these steps; the subagent that wrote this record could not.

1. **Create a TypeSafe account** at console.typesafe.ai and accept its terms (the Master Customer Agreement and DPA linked from docs.typesafe.ai/legal). Add credit if the account needs it.
2. **Create an API key** at console.typesafe.ai/keys and keep it in your password manager. Note the organization's limits at console.typesafe.ai/rate-limits.
3. If guard inputs must not be retained, **request zero data retention** through TypeSafe's support form, or take the OpenRouter fallback.
4. **Check the script** against the local fake server (no key, no cost), as the spike [README](../../spikes/s4-decision-model/README.md) shows. Run every command from `spikes/s4-decision-model`.
5. **Run it against TypeSafe directly**, with the key exported as `S4_API_KEY`. The cost estimate uses the standard $0.042 per million input tokens (the default), the rate this record's cost figures use, even while the introductory rate lasts.
   `S4_ENDPOINT=https://api.typesafe.ai/v1/systemone S4_MODEL=jev-1.16.0 python3 latency.py -n 200 --probe-errors --json-out results-typesafe.json`
   Two hundred calls give a p99 with more than one sample behind it, and cost about $0.013 at the standard rate.
6. **Run it through agentgateway**, using the release that S2 pins and the `decisions.yaml` configuration in the spike README, and stop the gateway afterwards:
   `S4_ENDPOINT=http://localhost:4000/v1/decisions S4_SHAPE=decisions S4_MODEL=jev-1.16.0 python3 latency.py --no-auth -n 200 --probe-errors --json-out results-agentgateway.json`
7. **Fill in the results below**, check them against the decision, and change the status to Accepted (or revise the decision). Take timeouts from `latency_ms_all_calls` where it appears. Through agentgateway a refusal is a 502, so count refusals from `error_kinds` and confirm them from the bodies in the JSON file. **Copy each distinct error shape into "Error shapes seen" below**: the full body, plus any header that differs between a refusal and an upstream failure, for every distinct 502 and for the probe. 5.1 builds its 502 mapping from this record, not from the local JSON files, which hold response headers and stay uncommitted (the spike's `.gitignore` covers them).

## Results

To be filled in from the runs above.

| Run | p50 | p95 | p99 | Mean input tokens | Cost per call (reported; estimated at $0.042/M) | Refusals (agentgateway: refusal 502s) | Errors by kind | Model that answered |
|-----|-----|-----|-----|-------------------|-------------------------------------|----------|------------------|---------------------|
| TypeSafe direct | | | | | | | | |
| Through agentgateway | | | | | | | | |

Error shapes seen (each distinct 502 with its telling headers, and the probe's body), copied from the JSON files:

## Sources

All read on 2026-12-27.

- TypeSafe: [models and pricing](https://docs.typesafe.ai/models), [System One API](https://docs.typesafe.ai/api/system-one.md), [request rules and errors](https://docs.typesafe.ai/api/errors.md), [regional endpoints](https://docs.typesafe.ai/api/regional-endpoints.md), [model changelog](https://docs.typesafe.ai/changelog.md), [Python SDK retries](https://docs.typesafe.ai/sdk/python/api/retries.md), [legal](https://docs.typesafe.ai/legal.md), [data processing agreement](https://typesafe.ai/legal/data-processing), [status page](https://status.typesafe.ai)
- OpenRouter: [Jev guide](https://openrouter.ai/docs/guides/community/jev), [Decisions schema](https://openrouter.ai/docs/guides/features/decisions-schema.md), [Decisions API reference](https://openrouter.ai/docs/api/api-reference/decisions/submit-a-decisions-request), [System One API reference](https://openrouter.ai/docs/api/api-reference/systemone/submit-a-system-one-request), [Jev 1.14 endpoints](https://openrouter.ai/api/v1/models/typesafe/jev-1.14/endpoints), [Jev 1.16 endpoints](https://openrouter.ai/api/v1/models/typesafe/jev-1.16/endpoints), [zero data retention](https://openrouter.ai/docs/guides/features/zdr), [data collection](https://openrouter.ai/docs/guides/privacy/data-collection), [FAQ (credit fee)](https://openrouter.ai/docs/faq)
- AIMLAPI: [decision models](https://docs.aimlapi.com/api-references/decision-models), [Jev reference](https://docs.aimlapi.com/api-references/decision-models/typesafe/jev), [Jev model page](https://aimlapi.com/models/typesafe-jev-latest), [privacy policy](https://aimlapi.com/privacy-policy)
- agentgateway: [Decisions and Jev announcement](https://agentgateway.dev/blog/2026-10-12-openai-decisions-api-jev-agentgateway/), [Decisions API (standalone)](https://agentgateway.dev/docs/standalone/latest/documentation/llm/api-types/decisions/), [Decisions API (Kubernetes)](https://agentgateway.dev/docs/kubernetes/latest/documentation/llm/api-types/decisions/), [TypeSafe provider](https://agentgateway.dev/docs/kubernetes/latest/integrations/llm/providers/typesafe/), [OpenRouter provider](https://agentgateway.dev/docs/standalone/main/llm/providers/openrouter/)
- Benchmarks: [LiteLLM, Jev classifier](https://docs.litellm.ai/blog/jev-auto-router-benchmark), [themsquared/jev-benchmark](https://github.com/themsquared/jev-benchmark)
