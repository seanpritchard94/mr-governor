# infra/decisions

Configuration for two extra **decision-model bindings**: TypeSafe's `jev-1.14.0`, and a second vendor's model, Google's Gemini Decision 2 through OpenRouter's Decisions API, as `gemini-decision-2`. It shows that switching a use from one decision model to another, even across vendors, is configuration alone: no code in the core changes.

A decision model answers a typed question (such as "was this phase transition justified?") with probabilities rather than text (see "Words you will meet" in the [top-level README](../../README.md#words-you-will-meet)). Each model needs a **calibration record** per question before a use may rely on it.

## Where it fits

This is not an image and not part of the default compose stack. It is a set of files that a decision caller (today, the engine's transition check) reads when its settings point here, plus an on-demand gateway configuration for refitting the calibration records.

| File | What it is |
|------|------------|
| `model-catalog.yaml` | A deployment model catalog: the core's default catalog, unchanged, plus `jev-1.14.0` (priced from TypeSafe's models page) and `gemini-decision-2` (priced from OpenRouter's model page). The model catalog is the only price list, and a caller refuses a model it cannot price, so every reader of a catalog in this binding names this file. |
| `records/` | Calibration records for `jev-1.14.0` and `gemini-decision-2` on the core's three questions (`transition.justified@v1`, `transition.directive-applied@v1`, `memory.durable-specific@v1`), fitted live on 2026-12-28 from the same labelled sets as the core's records (`packages/governor-core/calibration/labelled/`). All provisional. |
| `gateway.yaml` | The calibration gateway (`packages/governor-core/calibration/gateway.yaml`) with two more routes: `jev-1.14.0` to TypeSafe, and `gemini-decision-2` to OpenRouter's `/api/v1/decisions` (a custom provider declaring the `systemOne` format, which sends `google/gemini-decision-2` upstream). A deployment's LLM listener needs the same routes. |

Google takes no dot in a question key, so the second vendor also needs the `decisions-keys` adapter, a decorator that rewrites question keys (`transition_justified` for `transition.justified`), around the usual `decisions-api` client.

## Using it

As of 2026-12-28, the engine's transition check is the use that reads these files. Switching it to `jev-1.14.0` changes three settings from the default: the source's `model`, the catalog every client reads (`model_catalog`), and `calibration_dir`:

```yaml
# The engine's settings, shown as YAML (GOVERNOR_MODEL_CATALOG and GOVERNOR_TRANSITION_CHECK, as JSON)
model_catalog: infra/decisions/model-catalog.yaml        # the engine's own catalog
transition_check:
  calibration_dir: infra/decisions/records
  sources:
    - name: decisions-api
      model: jev-1.14.0                                   # was jev-1.16.0
      client:
        adapter: decisions-api
        options: {base_url: "https://agentgateway:4443", model_catalog: infra/decisions/model-catalog.yaml}
    - &judge
      name: llm-judge
      model: claude-haiku-5-5
      client:
        adapter: llm-judge
        options:
          model_catalog: infra/decisions/model-catalog.yaml
          client: {adapter: anthropic, options: {base_url: "https://agentgateway:4443"}}
  escalation: *judge
```

The sources are asked in order (the decision model, then the LLM judge), and `escalation` is where an uncertain or refused answer goes. Every source and the escalation need a calibration record for their question: the core's own, plus any in `calibration_dir`, which may add records but not redefine one. Switching to the second vendor changes the first source again: its model, and a `decisions-keys` adapter around the same `decisions-api` selection:

```yaml
    - name: decisions-api
      model: gemini-decision-2                            # was jev-1.16.0
      client:
        adapter: decisions-keys                           # sends transition_justified, not transition.justified
        options:
          client:
            adapter: decisions-api
            options: {base_url: "https://agentgateway:4443", model_catalog: infra/decisions/model-catalog.yaml}
```

Two safety checks stop a misconfigured engine at start-up, and both are tested: without `calibration_dir` it raises `CalibrationGateError` (no record for `jev-1.14.0`), and with the core's default catalog it refuses the model because it is not priced.

## Extension points

**Bind another decision model.** Follow this directory's pattern:

1. Copy the core's model catalog and add the model with its price.
2. Add a route for it to a copy of the calibration gateway, and to the deployment's LLM listener (`infra/agentgateway/models/live.yaml`).
3. Fit a calibration record per question (below) into a records directory.
4. Point the use's settings at the catalog, the records and the model. If the vendor restricts question keys, wrap the client in `decisions-keys`.

A vendor whose API is not the Decisions API needs its own `DecisionClient` adapter, a sibling of `adapters/decisions-api` that passes the decision-client contract suite in `governor-testkit`.

### Refitting the records

This is paid: one call per labelled line (64 calls a model, about 21,000 to 34,000 input tokens, well under $0.01). Run the gateway on loopback with the keys in its environment only, ask the model, then remove the gateway:

```sh
docker run -d --rm --name mrg-calibration-agw -p 127.0.0.1:4794:4000 \
  -e TYPESAFE_API_KEY -e ANTHROPIC_API_KEY -e OPENROUTER_API_KEY \
  -v "$PWD/infra/decisions/gateway.yaml:/gateway/config.yaml:ro" \
  cr.agentgateway.dev/agentgateway:v1.8.1@sha256:d6298255637ec9712b02287d7eb097dc419dd2093b0946567714b51838b9b695 \
  -f /gateway/config.yaml
for Q in transition.justified@v1 transition.directive-applied@v1 memory.durable-specific@v1; do
  env -u ANTHROPIC_API_KEY -u TYPESAFE_API_KEY uv run mrg decisions calibrate --question $Q \
    --model jev-1.14.0 --adverse when:false --out infra/decisions/records \
    --labels packages/governor-core/calibration/labelled/$Q.jsonl \
    --client "{\"adapter\": \"decisions-api\", \"options\": {\"base_url\": \"http://127.0.0.1:4794\", \"timeout_seconds\": 10, \"model_catalog\": \"$PWD/infra/decisions/model-catalog.yaml\"}}"
done
docker rm -f mrg-calibration-agw
```

For `gemini-decision-2` (the command above already passes `OPENROUTER_API_KEY`), give `--model gemini-decision-2`, and wrap the client: `{"adapter": "decisions-keys", "options": {"client": <the decisions-api selection above>}}`.

## Tests

- `uv run pytest services/engine/tests/unit/test_second_binding.py`: the engine binds each model from settings with the real adapters, refuses to start without its records or its catalog, reads the same answer against each binding's own record, and fails if `model-catalog.yaml` drifts from the core's default (its entries, `as_of` and `source`) or `gateway.yaml` drifts from the core's calibration gateway.
- The live transition-check test runs all three bindings against the calibration gateway above. It is paid and runs on demand:

  ```sh
  MRG_TRANSITION_LIVE_URL=http://127.0.0.1:4794 uv run pytest services/engine/tests/live/test_live_transition_check.py -s
  ```

## Learn more

- [Decision record 0025](../../docs/decisions/0025-second-decision-binding.md): the second binding, `jev-1.14.0`
- [Decision record 0032](../../docs/decisions/0032-second-vendor-decision-model.md): the second vendor, `gemini-decision-2`
- [Decision record 0035](../../docs/decisions/0035-decision-policies-and-calibration.md): decision policies and calibration
- [Reference architecture, section 7.3](../../docs/design/reference-architecture.md#73-decision-models): decision models
- [`packages/governor-core/calibration/`](../../packages/governor-core/calibration/README.md): the core's records, labelled sets and calibration gateway
