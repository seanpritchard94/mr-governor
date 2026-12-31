# governor-decisions-llm-judge

A decision client that answers typed questions with any chat model, by asking for one JSON object and validating it strictly. It is the fallback when no decision model can answer: slower and dearer than Jev, but it works through every gateway and provider. It is also the usual escalation source for an uncertain answer.

## Where it fits

- **Layer:** adapter. It implements the `DecisionClient` port (`governor_core.ports.decisions`) on top of the `ModelClient` port (`governor_core.ports.model`).
- **Runs in:** whichever service asks the question. guard-service, the engine and memory-service all install it.
- **Calls:** a chat model adapter (such as [`llm-anthropic`](../llm-anthropic/)) bound to the gateway's LLM listener. It builds that adapter by name from installed entry points, so it imports no other adapter. It holds no provider key: the model adapters take none, and the gateway holds it.
- **Fallback:** the second link of a `DecisionFallback` chain, after [`decisions-api`](../decisions-api/) (see "The fallback chain" below and [architecture section 7.3](../../docs/design/reference-architecture.md#73-decision-models)).

## Using it

Entry point: group `governor.decisions`, name `llm-judge`. Select it as a decision source's `client` (guard-service's `GOVERNOR_DECISIONS`, the engine's `GOVERNOR_TRANSITION_CHECK`, memory-service's `GOVERNOR_TRIAGE`), as a source, the `escalation`, or both. The service adds the source's `model` to the options. From [`infra/decisions`](../../infra/decisions/README.md), for the engine:

```yaml
- name: llm-judge
  model: claude-haiku-5-5
  client:
    adapter: llm-judge
    options:
      model_catalog: infra/decisions/model-catalog.yaml
      client: {adapter: anthropic, options: {base_url: "https://agentgateway:4443"}}
```

Options (`LlmJudgeOptions`, unknown keys rejected):

| Option | Default | Meaning |
|--------|---------|---------|
| `client` | required | The chat model adapter: a `governor.model` selection such as `anthropic` or `openai`, with its own options. |
| `model` | `claude-haiku-5-5` | A priced `chat` model in the catalog. An unpriced model stops start-up, before any connection opens. |
| `timeout_seconds` | 15 | The whole call's deadline. |
| `max_tokens` | 1024 | The reply's limit. A reply cut off there is unavailable, not answered. |
| `breaker_failures` | 5 | Consecutive failures that open the circuit breaker. |
| `breaker_reset_seconds` | 30 | How long the breaker stays open before one trial call. |
| `model_catalog` | the core's default | A catalog file. It is passed to the `client` adapter too, so both price from one list. If only the client's options name a catalog, the judge reads that one; two different catalogs stop start-up. |

The loader wraps the judge in a circuit breaker that counts `DecisionUnavailableError` and not `DecisionRequestError`. It never retries: LLM retries belong to the gateway.

What it sends and reads: a fixed system prompt (`JUDGE_SYSTEM_PROMPT`), the questions as JSON in an instruction section, and the input as a separate section framed as data, which the model is told not to follow (presentation, not a control). It reads back one JSON object, `{"answers": [...]}`: per question, a `probability` (predicate), `probabilities` over the options (choice, score) or `refused` with a `reason`. The object is validated with unknown fields forbidden. A code fence around it is tolerated.

| Reply | Result |
|-------|--------|
| A JSON object (bare or in a code fence) with an answer per question | `Probability`, `Distribution` (options left out get 0; a sum off by up to 0.02 is renormalized) or `Refused` |
| Stop reason `refusal` | `Refused` for every question |
| Cut off at `max_tokens`, unreadable, a missing or extra answer, an option not offered | `DecisionUnavailableError` |
| A refused model request (HTTP 400, 404, 413, 415, 422, or no status) | `DecisionRequestError` |
| Any other model failure, a timeout, an open breaker inside the model client | `DecisionUnavailableError` |

Telemetry: under the core's `Monitoring` decorator with `SpanKind.DECISION`, the `decisions.decide` span carries the model the judge named and the model that answered, the usage, the cost (metered inline by the model client from the catalog) and the refused questions (`governor_core.telemetry.DecisionAttr`).

## The fallback chain

`governor_core.decorators.DecisionFallback` (Chain of Responsibility) asks its links in order and returns the first answers. A link that raises `DecisionUnavailableError`, `CircuitOpenError` or `PortTimeoutError` passes the question on; a `DecisionRequestError` propagates. When every link fails, the use's fail mode applies: `closed` raises `DecisionFallbackExhaustedError`, and `open` answers every question with `Refused` marked fail-open (`is_fail_open`; no adapter sets that mark, so a model's reason cannot forge it).

The services build the chain from their `sources` list (`governor_core.decisions.build_decision_sources`). A composition root that builds one by hand looks like this:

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

## Extension points

- **Another chat provider** needs no change here: point `client` at any `governor.model` adapter that accepts a `model_catalog` option, and make `model` a priced `chat` model in the catalog.
- **A different judging method** (another prompt, a provider's native structured output) is a sibling `DecisionClient` adapter, published under `governor.decisions`, that passes `governor_testkit.contracts.decisions.DecisionClientContract`. `LlmJudgeDecisionClient` can also be built directly with any `ModelClient`.

## Tests

```sh
uv run pytest adapters/decisions-llm-judge/tests
```

- `tests/unit/` checks the request, the reply mapping, the failure mapping, the span, the options, the breaker, and the fallback chain over the real `decisions-api` adapter, against the testkit's scripted LLM.
- `tests/contract/` runs the `DecisionClientContract` suite.
- `tests/live/` is skipped unless `MRG_JUDGE_LIVE_URL` is set (see below).

### Live check

`tests/live/` makes four paid Haiku 5.5 calls (about $0.001) through a real agentgateway's LLM listener. The test process holds no key. Run the gateway first, from the repository root, with the key in your environment (passed by name, never printed), and remove it afterwards:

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

## Learn more

- [Decision record 0017](../../docs/decisions/0017-llm-judge-and-fallback-chain.md): the judge and the fallback chain.
- [`decisions-api`](../decisions-api/): the decision model client it backs up.
