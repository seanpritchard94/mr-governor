# governor-decisions-api

A `DecisionClient` adapter (port `decisions`, entry point `decisions-api`) that asks typed questions through the Decisions API on the gateway's LLM listener (`POST /v1/decisions`, architecture 7.3, plan 5.1). It speaks only the OpenAI Decisions shape; for Jev, agentgateway's `typesafe` preset translates to TypeSafe's SystemOne format ([decision 0004](../../docs/decisions/0004-spike-s4-decision-model.md)). It holds no provider key: the gateway holds `TYPESAFE_API_KEY`.

Options: `base_url` (the LLM listener), `model` (default `jev-1.16.0`; it must be a `decisions` model in the catalog, so a model the catalog cannot price stops start-up), `timeout_seconds` (default 1, the guard path's), `breaker_failures` (default 5) and `breaker_reset_seconds` (default 30), `ca_bundle`, `model_catalog` and `token_file` (plan 3.3: the LLM listener requires the caller's token on `/v1/decisions`; the file is read on every call, and with none the gateway refuses the call with HTTP 401, a `DecisionRequestError`). The loader wraps the client in a circuit breaker that counts `DecisionUnavailableError` and not `DecisionRequestError` (`counts_as_decision_failure`). It never retries; retries belong to the gateway.

Mapping, as [decision 0015](../../docs/decisions/0015-decisions-api-adapter.md) records it:

| Reply | Result |
|-------|--------|
| 200 with an answer per question | `Probability` for a predicate; `Distribution` over the options for a choice or a score (options left out get 0; a sum off by rounding, up to 0.02, is renormalized); `Refused` for a `refusal` answer |
| 200 that does not fit (unreadable, a missing or extra answer, an option not offered) | `DecisionUnavailableError` |
| 400, 404, 413, 415, 422 | `DecisionRequestError` (a caller or configuration bug; does not trip the breaker) |
| any other status, including the gateway's `text/plain` 502 `failed to process LLM response`; a timeout; a transport error | `DecisionUnavailableError` (trips the breaker) |

Under the core's `Monitoring` decorator with `SpanKind.DECISION`, the `decisions.decide` span carries the questions (`name@v<version>`) and the input text, and the adapter adds the model it named and the model that answered, TypeSafe's `x-typesafe-request-id`, the HTTP status, the usage, the cost (metered inline from the catalog) and the refused questions (`governor_core.telemetry.DecisionAttr`). Errors carry the status and request id too.

Tests: `tests/unit/` checks the request shape, the answer and status mapping, the timeout, the span, the options and the breaker against an `httpx2.MockTransport`; `tests/contract/` runs the `DecisionClient` suite.

## Live check

`tests/live/` makes about eight paid Jev calls (well under $0.01) through a real agentgateway, and is skipped unless `MRG_DECISIONS_LIVE_URL` is set. Until the compose stack's LLM listener routes `jev-*` (3.3), run a gateway on loopback with the S4 configuration (`decisions.yaml` in the [spike README](../../spikes/s4-decision-model/README.md)), the key passed by name, and remove it afterwards:

```sh
docker run -d --rm --name decisions-agw -e TYPESAFE_API_KEY \
  -v "$PWD/decisions.yaml:/cfg/decisions.yaml:ro" -p 127.0.0.1:4790:4000 \
  cr.agentgateway.dev/agentgateway:v1.8.1@sha256:d6298255637ec9712b02287d7eb097dc419dd2093b0946567714b51838b9b695 \
  -f /cfg/decisions.yaml
MRG_DECISIONS_LIVE_URL=http://127.0.0.1:4790 uv run pytest adapters/decisions-api/tests/live
docker rm -f decisions-agw
```
