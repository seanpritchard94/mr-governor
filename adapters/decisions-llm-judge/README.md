# governor-decisions-llm-judge

A `DecisionClient` adapter (port `decisions`, entry point `llm-judge`) that emulates a decision with any chat model and structured output (architecture 7.3, plan 5.2). It is the fallback when no decision model can answer: slower and dearer than Jev, but it works through every gateway and provider. Its model calls go through a `ModelClient` bound to the gateway's LLM listener, so it holds no provider key.

Options: `client` (the chat model adapter, a `governor.model` selection such as `{"adapter": "anthropic", "options": {"base_url": "https://agentgateway:4443"}}`, built through the model port's registry), `model` (default `claude-haiku-5-5`; it must be a priced `chat` model in the catalog, so an unpriced model stops start-up), `timeout_seconds` (default 15), `max_tokens` (default 1024), `breaker_failures` (default 5) and `breaker_reset_seconds` (default 30), and `model_catalog` (passed to the `client` adapter too; if only the client's options name a catalog the judge reads that one, and two different catalogs stop start-up). The loader wraps the judge in a circuit breaker that counts `DecisionUnavailableError` and not `DecisionRequestError`. It never retries; retries belong to the gateway.

The judge sends a fixed system prompt, the questions as JSON and the input framed as data, and reads one JSON object back: per question, a `probability` (predicate), `probabilities` over the options (choice, score) or `refused` with a `reason`. The object is validated with unknown fields forbidden.

| Reply | Result |
|-------|--------|
| A JSON object (bare or in a code fence) with an answer per question | `Probability`, `Distribution` (options left out get 0; a sum off by up to 0.02 is renormalized) or `Refused` |
| Stop reason `refusal` | `Refused` for every question |
| Cut off at `max_tokens`, unreadable, a missing or extra answer, an option not offered | `DecisionUnavailableError` |
| A refused model request (HTTP 400, 404, 413, 415, 422, or no status) | `DecisionRequestError` |
| Any other model failure, a timeout, an open breaker inside the model client | `DecisionUnavailableError` |

Under the core's `Monitoring` decorator with `SpanKind.DECISION`, the `decisions.decide` span carries the model the judge named and the model that answered, the usage, the cost (metered inline by the model client from the catalog) and the refused questions (`governor_core.telemetry.DecisionAttr`).

## The fallback chain

`governor_core.decorators.DecisionFallback` (Chain of Responsibility) asks its links in order and returns the first answers. A link that raises `DecisionUnavailableError`, `CircuitOpenError` or `PortTimeoutError` passes the question on; a `DecisionRequestError` propagates. When every link fails, the use's fail mode applies: `closed` raises `DecisionFallbackExhaustedError`, `open` answers every question with `Refused` marked `fail_open` (`is_fail_open`; no adapter sets the field, so a model's reason cannot forge it). A composition root builds it per use:

```python
chain = DecisionFallback(
    [
        FallbackLink(
            "decisions-api", decorate(jev, Monitoring(monitor, SpanKind.DECISION), port="decisions")
        ),
        FallbackLink(
            "llm-judge", decorate(judge, Monitoring(monitor, SpanKind.DECISION), port="decisions")
        ),
    ],
    fail_mode=FailMode.CLOSED,
)
```

## Tests

`tests/unit/` checks the request, the reply mapping, the failure mapping, the span, the options, the breaker and the fallback chain over the real `decisions-api` adapter, against the testkit's scripted LLM; `tests/contract/` runs the `DecisionClient` suite.

## Live check

`tests/live/` makes four paid Haiku 5.5 calls (about $0.001) through a real agentgateway's LLM listener, and is skipped unless `MRG_JUDGE_LIVE_URL` is set. The test process holds no key. Run the gateway first, from the repository root, with the key in your environment (passed by name, never printed), and remove it afterwards:

```sh
docker run -d --rm --name mrg-judge-agw -p 127.0.0.1:4791:4000 -e ANTHROPIC_API_KEY \
  -v "$PWD/adapters/decisions-llm-judge/tests/live/gateway.yaml:/gateway/config.yaml:ro" \
  cr.agentgateway.dev/agentgateway:v1.8.1@sha256:d6298255637ec9712b02287d7eb097dc419dd2093b0946567714b51838b9b695 \
  -f /gateway/config.yaml
env -u ANTHROPIC_API_KEY MRG_JUDGE_LIVE_URL=http://127.0.0.1:4791 \
  uv run pytest adapters/decisions-llm-judge/tests/live -s
docker rm -f mrg-judge-agw
```

The listener is plain HTTP on the host's loopback for this on-demand check only; the compose stack's listener is HTTPS. It checks every question kind, a clean text against an injected one (the judge scored them 0.02 and 0.97 on 2026-12-28), and the fallback from a dead decision model to the live judge.
