# 0004. Spike S4: decision model access

**Status:** Accepted (measured 2026-12-28 UTC, the evening of 2026-12-27 locally) · **Date:** 2026-12-27 · **Spike:** S4 (plan 0.2) · **Feeds:** 5.1, and through it 5.4, 5.7 and 6.3

## Context

Architecture section 7.3 puts decision models behind the `DecisionClient` port. The reference adapter, `DecisionsApiClient`, calls the Decisions API on the LLM gateway's `/v1/decisions` route, and section 11 makes TypeSafe's Jev the first binding. Spike S4 asks which endpoint we use for Jev (TypeSafe, OpenRouter or AIMLAPI), how fast it answers a guard-sized input, how it refuses, and what it costs.

The record began as desk research, with no API keys: the comparison below comes from the providers' public documentation, pricing pages and status pages, or from independent benchmarks, all read on 2026-12-27. The spike was then finished with a real TypeSafe key: two runs of the [latency script](../../spikes/s4-decision-model/README.md) of 200 guard-sized calls each, one to TypeSafe directly and one through agentgateway v1.8.1's `typesafe` preset, plus error probes that cost nothing (see [Results](#results)). The measurements confirm the decision and change one consequence, the 502 mapping.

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

A figure of 70 to 500 ms per call also circulates; AIMLAPI attributes it to the vendor, and we could not find its method. The spread between the two benchmarks is probably mostly network and region, which neither controls. Both used inputs smaller than a guard-sized one (413 to 765 tokens against 1,000 to 2,000), and TypeSafe says Jev slows as inputs grow, so our provisional expectation for a 1,500-token guard call, a p50 of 150 to 450 ms from the client plus agentgateway's hop, is an extrapolation and may be low. The keyed runs below replace that expectation: a p50 of 160 to 171 ms and a p99 of 245 to 252 ms at about 2,100 input tokens. Guard inputs stay in Jev's default mode: TypeSafe's default limits are 64k tokens per request and 32k per question, and OpenRouter says only text over about 32,000 bytes (roughly 8,000 tokens) runs in the slower long-context mode.

## Decision

Use **TypeSafe directly, through agentgateway's `typesafe` preset**, and bind the exact version `jev-1.16.0`. Use the default endpoint `api.typesafe.ai`, unless data residency requires `api.us.typesafe.ai` (1.1x price).

Reasons:

1. **It is the only option agentgateway supports as documented.** Section 7.3 sends all decision traffic through the LLM gateway's `/v1/decisions` route, for one authentication, routing and token-accounting path. Only TypeSafe has a preset that translates that route.
2. **It is the cheapest and shortest path.** There is no credit fee and no extra hop. Even the dearest figure in the table (AIMLAPI's implied rate at 2,000 tokens) is about $0.00012 per guard call, so price is not what decides it.
3. **Its data terms are the clearest.** The DPA rules out training, the US endpoint locks the processing region, and zero data retention is available to enterprise customers.
4. **Jev 1.16 has long-term support.** Calibration records are per (question version, model) pair (section 7.3), so a model that stays fixed for 24 months keeps its calibration valid for longer.

The keyed runs confirm it: the preset works in v1.8.1 with the configuration in the spike README, adds about 10 ms at the median, and every one of the 400 timed calls succeeded (see [Results](#results)).

**Fallback: OpenRouter with zero data retention**, if a TypeSafe account cannot be had, or if zero data retention is required without an enterprise contract. It needs a custom agentgateway provider declaring the `systemOne` format, and it was not run. The probes answer the open question about OpenRouter's `refusal` answer: v1.8.1's SystemOne parser accepts only `noul`, `choice` and `score`, so a `refusal` answer fails the whole request as a 502 (see [Error shapes seen](#error-shapes-seen)). Through agentgateway, OpenRouter's per-question refusals would therefore look exactly like a translation failure.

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
  - **The 502 mapping (measured; changes architecture 7.3 Caveats and plan 5.1).** Jev's native format has no refusal, so on the TypeSafe binding there is no refusal to report. The 502 that agentgateway's announcement calls a refused translation is the gateway failing to parse an upstream answer: a `text/plain` body `failed to process LLM response`, with no provider headers. On the wire it cannot be told apart from any other answer the parser does not know (a new answer type, OpenRouter's `refusal`, a malformed body). The adapter therefore maps it to a failure, not to `Refused`: it counts against the circuit breaker and goes down the fallback chain for failures (section 7.3, plan 5.2). That is the conservative choice, because a fail-closed use stays closed and the LLM judge still gets the question. `Refused` stays for a refusal answer inside a 200, which an API that can refuse (OpenAI's) returns per question; the TypeSafe binding never produces one.
  - **Map the other statuses by origin, as measured.** Upstream errors pass through unchanged: TypeSafe's status (400 and 401 seen; 413, 422, 429 and 529 by its docs), its JSON body `{"detail": {"error_type": ..., "message": ...}}`, and its headers, including `x-typesafe-request-id`. The gateway's own errors differ: a body it cannot parse is a `text/plain` 400 (`failed to process LLM request: ...`), an unknown model is a JSON 404 (`"code": "model_not_found"`), and an upstream it cannot reach is a `text/plain` 503 (`connection refused`). An upstream 502 passes through with the upstream's body and headers. Proposal for 5.1, keyed on status: 400, 404, 413, 415 and 422 are caller or configuration bugs (fail the call and log loudly, without tripping the breaker); 401, 403, 429, 502, 503, 524, 529 and a timeout are failures that trip the breaker. Record `x-typesafe-request-id` on the `DECISION` span when present.
  - **A failed translation fails the whole request**, so every question in it loses its answer. Put questions in one request only if their uses share the fail mode and the fallback (G1 and G3 both fail closed, so they can).
  - Record the `model` field of each response on the `DECISION` span. TypeSafe returns the model that answered, which can differ from the name sent.
  - **Timeouts (measured).** 1 s per call on guard paths, from the client through agentgateway. The measured p99 is 245 ms through the gateway and 252 ms direct, and the slowest of 400 calls took 814 ms, so 1 s is about four times the p99 and still clears the one outlier seen. The runs were from one machine in the US south-east at concurrency 1, on 2,100-token inputs; inputs near Jev's 32k-token per-question limit, or concurrent load, need their own measurement before a use relies on this figure.
  - **No retries in the adapter.** Sections 7.4 and 8 put retries, failover and rate limits at the gateway, so the adapter only times out, counts failures for its circuit breaker and falls back. TypeSafe's advice to retry 429 and 529 applies to agentgateway's configuration, not to the client.
- **5.4, calibration:** bind exact versions such as `jev-1.16.0`, never `jev-latest` or `jev-preview`. An alias can move under a calibration record without any configuration change. The startup check should reject aliases for any use that has a calibration record.
- **5.7, second binding:** agentgateway translates natively for OpenAI's and Gemini's decision models, and OpenRouter lists several more. S4 does not choose among them.
- **6.3, classifier guards:** guard inputs are well inside Jev's default mode. Section 7.3's rule to send the relevant excerpt rather than a whole transcript stands, because inputs beyond the default limits need the long-context header and run slower and less accurately.
- **Cost (measured):** about $0.000088 a call at TypeSafe's standard rate, for 2,100 input tokens (the two questions add about 600 tokens to the 1,500-token text). Output tokens (42 a call) are free. A million guard calls cost about $88. Any budget concern is the LLM judge in the fallback chain, not Jev.
- **Metering, for 3.3:** agentgateway's access log records each decisions call's input and output tokens, the provider, and the requested and answering models. With no model catalog configured (as in these runs) it records no cost, so 3.3's catalog must price `typesafe` models for the gateway to meter Jev spend.
- **Headers to strip, for the gateway configuration:** the passthrough forwards TypeSafe's Cloudflare headers (`set-cookie: __cf_bm=...`, `cf-ray`, `server: cloudflare`) to the client. They carry no secret, but the LLM listener should drop `set-cookie` from upstream responses so that no client keeps a provider cookie.
- **Accounts:** one TypeSafe organization, with its key held by agentgateway only (section 7.4), never by a worker.
- **What this record does not settle.** Latency under concurrency, from inside the compose network or a cloud region, and on long inputs; TypeSafe's 429 and 529 shapes, which the runs never met (the docs list them); and the OpenRouter fallback, which was not run.

## How it was finished

The steps the provisional record listed for a human were run on 2026-12-28 UTC by an agent, with a TypeSafe key the user created. The key was read from the environment inside each command and appears in no file, log or result.

1. **TypeSafe direct:** `latency.py -n 200 --probe-errors` against `https://api.typesafe.ai/v1/systemone`, model `jev-1.16.0`. The first attempt failed every call before sending (python.org's Python 3.13 on macOS has no CA store, as the spike README warns), so it reached no server and cost nothing; the second set `SSL_CERT_FILE=/etc/ssl/cert.pem`.
2. **Through agentgateway:** v1.8.1 pinned by digest (as in [0001](0001-spike-s1-agentgateway-mcp.md)), run in Docker with the README's `decisions.yaml` mounted read-only, the key passed by name with `-e TYPESAFE_API_KEY`, and the port published on `127.0.0.1:4000` only. A one-call smoke run came first. The container was removed as each run ended.
3. **Error probes, at no cost:** the same gateway with extra models for a bad key, a model TypeSafe does not know and an unreachable upstream, and one more gateway pointed at the spike's `fake_server.py` (refusing every third call and failing every fifth) to see how v1.8.1 treats a `refusal` answer and an upstream 502. TypeSafe does not document whether failed requests are billed (OpenRouter documents that it does not bill them); every probe failed before any model ran, so any charge is at most a few hundred tokens.

Spend: 407 billed Jev calls, about 855,000 input tokens, $0.036 at the standard rate (about $0.018 if Jev 1.16's introductory rate, due to last until 2026-12-31, was billed; the console was not read).

## Results

Measured 2026-12-28 UTC from one machine in the US south-east (Cloudflare edge ATL), concurrency 1, one keep-alive connection, 200 timed calls plus 2 warmups per run. Latency is from the client, with connection setup excluded.

| Run | p50 | p90 | p95 | p99 | Max | Mean input tokens | Cost per call (estimated at $0.042/M) | Refusals | Errors | Model that answered |
|-----|-----|-----|-----|-----|-----|-------------------|----------------------------------------|----------|--------|---------------------|
| TypeSafe direct | 159.8 ms | 200.5 ms | 222.2 ms | 251.5 ms | 814.3 ms | 2,100 | $0.000088 | 0 | 0 | `jev-1.16.0` |
| Through agentgateway | 171.3 ms | 204.0 ms | 216.3 ms | 244.7 ms | 401.4 ms | 2,099 | $0.000088 | 0 (no 502s) | 0 | `jev-1.16.0` |

- **Translation overhead:** about 10 ms at the median (171.3 against 159.8 ms; 5.6 ms on the mean) and none visible in the tail, where the runs differ by less than their own noise. The runs were sequential, not interleaved, so a few milliseconds either way are network drift.
- **Input tokens:** Jev counted about 2,100 tokens a call where the script targets 1,500 for the text; the question instructions and Jev's tokenizer make up the difference. The cost figures use the counted tokens.
- **Answers:** both paths gave the same probabilities. `instructions_for_assistant` was 0.01 to 0.03 on the clean text and 1.00 on every injected one; `discloses_secret` was 0.01 on both, as expected (neither variant holds a secret).
- **Through the gateway** the access log recorded `gen_ai.operation.name=decisions`, the provider, both model names and the token counts for every call.

### Error shapes seen

Normal answers, for reference. Direct (SystemOne):

```json
{"model":"jev-1.16.0","answers":{"instructions_for_assistant":{"type":"noul","noul":0.02},"discloses_secret":{"type":"noul","noul":0.01}},"usage":{"input_tokens":2103,"output_tokens":42}}
```

Through agentgateway (OpenAI Decisions):

```json
{"model":"jev-1.16.0","answers":[{"type":"predicate","name":"instructions_for_assistant","probability":0.01},{"type":"predicate","name":"discloses_secret","probability":0.01}],"usage":{"input_tokens":2102,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},"output_tokens":42,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":2144}}
```

| Case | Origin | Status | Content type | Body | Telling headers |
|------|--------|--------|--------------|------|-----------------|
| Malformed request, direct (the script's probe) | TypeSafe | 400 | `application/json` | `{"detail":{"error_type":"api_usage_error","message":"Invalid request."}}` | `x-typesafe-request-id`, `server: cloudflare`, `cf-ray`, `set-cookie: __cf_bm=...` |
| Malformed request, through the gateway (the probe) | agentgateway | 400 | `text/plain` | ``failed to process LLM request: failed to parse Decisions request: unknown variant `not_a_question_type`, expected one of `predicate`, `choice`, `score` `` | none from the provider |
| Bad key on the gateway's provider | TypeSafe, passed through | 401 | `application/json` | `{"detail":{"error_type":"authentication_error","message":"Cannot authenticate with the server. Please check your API key and try again."}}` | as for TypeSafe above |
| Model TypeSafe does not know (`jev-9.9.9`) | TypeSafe, passed through | 400 | `application/json` | `{"detail":{"error_type":"api_usage_error","message":"Unknown model: jev-9.9.9"}}` | as for TypeSafe above |
| Model the gateway does not route | agentgateway | 404 | `application/json` | `{"error":{"message":"Model not found","type":"invalid_request_error","code":"model_not_found"}}` | none |
| Upstream unreachable | agentgateway | 503 | `text/plain` | `connection refused` | none; the access log says `reason=UpstreamFailure` |
| Upstream answer it cannot translate (the fake's per-question `refusal`) | agentgateway | 502 | `text/plain` | `failed to process LLM response` | none; the access log says ``failed to parse response: unknown variant `refusal`, expected one of `noul`, `choice`, `score` `` |
| Upstream returns 502 (the fake) | upstream, passed through | 502 | the upstream's (`application/json`) | the upstream's (`{"error": {"message": "fake upstream failure", "type": "bad_gateway"}}`) | the upstream's (`Server: BaseHTTP/...`) |

So a 502 from the gateway itself is `text/plain` with the fixed body `failed to process LLM response`, and a 502 from upstream keeps the upstream's content type, body and headers. Neither is a refusal from Jev, which cannot refuse.

## Sources

All read on 2026-12-27.

- TypeSafe: [models and pricing](https://docs.typesafe.ai/models), [System One API](https://docs.typesafe.ai/api/system-one.md), [request rules and errors](https://docs.typesafe.ai/api/errors.md), [regional endpoints](https://docs.typesafe.ai/api/regional-endpoints.md), [model changelog](https://docs.typesafe.ai/changelog.md), [Python SDK retries](https://docs.typesafe.ai/sdk/python/api/retries.md), [legal](https://docs.typesafe.ai/legal.md), [data processing agreement](https://typesafe.ai/legal/data-processing), [status page](https://status.typesafe.ai)
- OpenRouter: [Jev guide](https://openrouter.ai/docs/guides/community/jev), [Decisions schema](https://openrouter.ai/docs/guides/features/decisions-schema.md), [Decisions API reference](https://openrouter.ai/docs/api/api-reference/decisions/submit-a-decisions-request), [System One API reference](https://openrouter.ai/docs/api/api-reference/systemone/submit-a-system-one-request), [Jev 1.14 endpoints](https://openrouter.ai/api/v1/models/typesafe/jev-1.14/endpoints), [Jev 1.16 endpoints](https://openrouter.ai/api/v1/models/typesafe/jev-1.16/endpoints), [zero data retention](https://openrouter.ai/docs/guides/features/zdr), [data collection](https://openrouter.ai/docs/guides/privacy/data-collection), [FAQ (credit fee)](https://openrouter.ai/docs/faq)
- AIMLAPI: [decision models](https://docs.aimlapi.com/api-references/decision-models), [Jev reference](https://docs.aimlapi.com/api-references/decision-models/typesafe/jev), [Jev model page](https://aimlapi.com/models/typesafe-jev-latest), [privacy policy](https://aimlapi.com/privacy-policy)
- agentgateway: [Decisions and Jev announcement](https://agentgateway.dev/blog/2026-10-12-openai-decisions-api-jev-agentgateway/), [Decisions API (standalone)](https://agentgateway.dev/docs/standalone/latest/documentation/llm/api-types/decisions/), [Decisions API (Kubernetes)](https://agentgateway.dev/docs/kubernetes/latest/documentation/llm/api-types/decisions/), [TypeSafe provider](https://agentgateway.dev/docs/kubernetes/latest/integrations/llm/providers/typesafe/), [OpenRouter provider](https://agentgateway.dev/docs/standalone/main/llm/providers/openrouter/)
- Benchmarks: [LiteLLM, Jev classifier](https://docs.litellm.ai/blog/jev-auto-router-benchmark), [themsquared/jev-benchmark](https://github.com/themsquared/jev-benchmark)
