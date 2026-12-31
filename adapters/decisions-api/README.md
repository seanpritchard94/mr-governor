# governor-decisions-api

A decision client that asks typed questions of a hosted decision model, such as TypeSafe's Jev, through the Decisions API (`POST /v1/decisions`) on agentgateway, which holds the provider key. It is normally the first, and fastest, source wherever mr-governor asks a calibrated question: guard-service's classifier guard, the engine's transition check, and memory triage.

## Where it fits

- **Layer:** adapter. It implements the `DecisionClient` port (`governor_core.ports.decisions`). A decision model answers catalogued questions (the core's `governor_core/questions/core.yaml`, plus each domain's `questions.yaml`) with probabilities, which a calibration record turns into a verdict.
- **Runs in:** whichever service asks the question. guard-service, the engine and memory-service all install it.
- **Calls:** only agentgateway: its LLM listener (4443, on the control network, for the engine), its decisions listener (5443, on the guard network, for guard-service) or its memory-decisions listener (6443, on the memory network, for memory-service's triage). All three serve the same routes and policies. The client speaks the OpenAI Decisions shape; for Jev, agentgateway's `typesafe` preset translates that to TypeSafe's SystemOne format ([decision record 0004](../../docs/decisions/0004-spike-s4-decision-model.md)).
- **Holds no provider key.** The gateway holds `TYPESAFE_API_KEY`. The client sends only the caller's own token.
- **Fallback.** It is normally the first link of a `DecisionFallback` chain (decision model, then [the LLM judge](../decisions-llm-judge/), then the use's fail mode). See [architecture section 7.3](../../docs/design/reference-architecture.md#73-decision-models) and the [codebase tour](../../docs/guides/codebase-tour.md).

## Using it

Entry point: group `governor.decisions`, name `decisions-api`. A service selects it as a decision source's `client`:

- guard-service: `GOVERNOR_DECISIONS` (`sources`, `escalation`).
- engine: `GOVERNOR_TRANSITION_CHECK` (`sources`, `escalation`).
- memory-service: `GOVERNOR_TRIAGE` (`sources`, `escalation`).

Each adds the source's `model` to the client's options. The live compose stack (`infra/compose/live.override.yaml`) selects it for guard-service like this:

```json
{"sources": [{"name": "jev", "model": "jev-1.16.0", "client": {"adapter": "decisions-api",
  "options": {"base_url": "https://agentgateway:5443", "ca_bundle": "/certs/ca/ca.crt",
              "token_file": "/decision-token/token"}}}]}
```

Options (`DecisionsApiOptions`, unknown keys rejected):

| Option | Default | Meaning |
|--------|---------|---------|
| `base_url` | required | The gateway listener the caller can reach: `https://agentgateway:4443` from the engine, `https://agentgateway:5443` from guard-service, `https://agentgateway:6443` from memory-service. |
| `model` | `jev-1.16.0` | An exact model version, never an alias. It must be a `decisions` model in the model catalog, so a model the catalog cannot price stops start-up. |
| `timeout_seconds` | 1 | One deadline over the whole call, connection included (the guard path's budget, about four times Jev's measured p99). |
| `breaker_failures` | 5 | Consecutive failures that open the circuit breaker. |
| `breaker_reset_seconds` | 30 | How long the breaker stays open before one trial call. |
| `ca_bundle` | system store | CA bundle that verifies the listener, such as the stack's development CA. |
| `model_catalog` | the core's default | A catalog file in place of the default, for example `infra/decisions/model-catalog.yaml`. |
| `token_file` | none | A file holding the caller's token. It is read on every call, so a rotating token works. If the file is missing or empty when a call is made, the call raises `DecisionRequestError` and sends nothing: a configuration error, so it neither trips the breaker nor falls back, and it propagates whatever the use's fail mode (a guard fails closed). It is checked per call rather than at start-up because the token's writer may start after the caller (in the compose stack the engine writes it and starts after guard-service). On each `up` the compose stack's `init` removes a token file older than a minute (expired at the live stack's 60 s lifetime), so a file left by an earlier stack does not stand in for a missing one (a `restart` or `start` of the engine skips `init`). A token the gateway refuses, such as one that expired because the engine stopped rotating it, is still HTTP 401 and a `DecisionUnavailableError`, which trips the breaker and falls back. |

The loader wraps the client in a circuit breaker that counts `DecisionUnavailableError` but not `DecisionRequestError` (`counts_as_decision_failure`). While it is open, calls fail at once with `CircuitOpenError`, so the fallback chain moves on. The adapter never retries: retries belong to the gateway. A composition root that holds the token itself can build `DecisionsApiClient` directly with its own `httpx2.Auth`.

How replies map to results ([decision record 0015](../../docs/decisions/0015-decisions-api-adapter.md)):

| Reply | Result |
|-------|--------|
| 200 with an answer per question | `Probability` for a predicate; `Distribution` over the options for a choice or a score (options left out get 0; a sum off by rounding, up to 0.02, is renormalized); `Refused` for a `refusal` answer |
| 200 that does not fit (unreadable, a missing or extra answer, an option not offered) | `DecisionUnavailableError` |
| 400, 404, 413, 415, 422 | `DecisionRequestError` (a caller or configuration bug; does not trip the breaker) |
| Any other status, including the gateway's `text/plain` 502 `failed to process LLM response`; a timeout; a transport error | `DecisionUnavailableError` (trips the breaker) |

Telemetry: under the core's `Monitoring` decorator with `SpanKind.DECISION`, the `decisions.decide` span carries the questions (`name@v<version>`) and the input text. The adapter adds the model it named, the model that answered, TypeSafe's `x-typesafe-request-id`, the HTTP status, the usage, the cost (metered inline from the catalog) and the refused questions (`governor_core.telemetry.DecisionAttr`). Errors carry the status and request id too.

## Extension points

- **Another Decisions API vendor** needs no code: add its model to a model catalog, a route in the gateway's LLM routes (which all three LLM-route listeners serve), and calibration records ([`infra/decisions`](../../infra/decisions/README.md) does this for `jev-1.14.0` and `gemini-decision-2`). A vendor with narrow question keys also needs [`decisions-keys`](../decisions-keys/) around this adapter.
- **A vendor with a different wire format** gets a sibling adapter: a class with `async decide(input, questions) -> tuple[Answer, ...]`, published under `governor.decisions`, that maps the vendor's failures to `DecisionRequestError` or `DecisionUnavailableError` and passes `governor_testkit.contracts.decisions.DecisionClientContract`. The helpers `distribution_over` and `in_question_order` in `governor_core.ports.decisions` do the answer matching this adapter does.

## Tests

```sh
uv run pytest adapters/decisions-api/tests
```

- `tests/unit/` checks the request shape, the answer and status mapping, the timeout, the span, the options and the breaker against an `httpx2.MockTransport`.
- `tests/contract/` runs the `DecisionClientContract` suite.
- `tests/live/` is skipped unless `MRG_DECISIONS_LIVE_URL` is set (see below).

### Live check

`tests/live/` makes about eleven paid Jev calls (well under $0.01) through a real agentgateway: eight in `test_live_gateway.py` and one per core question in `test_live_questions.py`. The test process holds no key. Run a gateway on loopback with the S4 configuration (`decisions.yaml` in the [spike README](../../spikes/s4-decision-model/README.md)), pass the key by name, and remove the gateway afterwards:

```sh
docker run -d --rm --name decisions-agw -e TYPESAFE_API_KEY \
  -v "$PWD/decisions.yaml:/cfg/decisions.yaml:ro" -p 127.0.0.1:4790:4000 \
  cr.agentgateway.dev/agentgateway:v1.8.1@sha256:d6298255637ec9712b02287d7eb097dc419dd2093b0946567714b51838b9b695 \
  -f /cfg/decisions.yaml
MRG_DECISIONS_LIVE_URL=http://127.0.0.1:4790 uv run pytest adapters/decisions-api/tests/live
docker rm -f decisions-agw
```

## Learn more

- [Decision record 0004](../../docs/decisions/0004-spike-s4-decision-model.md): the Jev spike, the timeout and the error classes.
- [Decision record 0015](../../docs/decisions/0015-decisions-api-adapter.md): this adapter's mapping.
- [Decision record 0017](../../docs/decisions/0017-llm-judge-and-fallback-chain.md): the fallback chain.
- [`decisions-llm-judge`](../decisions-llm-judge/), [`decisions-keys`](../decisions-keys/), [`guard-promptguard`](../guard-promptguard/): the other decision clients.
