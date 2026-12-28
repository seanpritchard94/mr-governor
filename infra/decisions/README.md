# The second decision bindings: jev-1.14.0 and a second vendor (plan 5.7)

This directory binds two more decision models: TypeSafe's `jev-1.14.0`, with configuration and calibration records only ([decision record 0025](../../docs/decisions/0025-second-decision-binding.md)), and a second vendor's, Google's Gemini Decision 2 through OpenRouter's Decisions API, as `gemini-decision-2` ([decision record 0032](../../docs/decisions/0032-second-vendor-decision-model.md)). The second also needs the `decisions-keys` adapter in its selection, because Google takes no dot in a question key; no code in the core changes for either. It is not an image; the files are read by the engine (or any decision caller) and by an on-demand calibration gateway.

| File | What it is |
|------|------------|
| `model-catalog.yaml` | A deployment model catalog: the core's default, unchanged, plus `jev-1.14.0` (priced from TypeSafe's models page) and `gemini-decision-2` (priced from OpenRouter's model page). The catalog is the only price list, so every reader of a catalog names this file. `services/engine/tests/unit/test_second_binding.py` fails if the copy drifts from the default (its entries, `as_of` and `source`). |
| `records/` | Calibration records for `jev-1.14.0` and `gemini-decision-2` on the core's three questions, fitted live on 2026-12-28 from the same labelled sets as the core's records (`packages/governor-core/calibration/labelled/`). All provisional. |
| `gateway.yaml` | The calibration gateway (`packages/governor-core/calibration/gateway.yaml`) with two more routes: `jev-1.14.0` to TypeSafe, and `gemini-decision-2` to OpenRouter's `/api/v1/decisions` (a custom provider declaring the `systemOne` format, which sends `google/gemini-decision-2` upstream). A deployment's LLM listener needs the same routes. The same test fails if it drifts from the core's. |

## Switching

As of 2026-12-28 the engine's transition check (plan 5.5) is the use that reads these files. The binding differs from the default in three settings: the source's `model`, the catalog every client reads (`model_catalog`), and `calibration_dir`:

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

The second vendor changes the first source again: its model, and a `decisions-keys` adapter around the same `decisions-api` selection:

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

Without `calibration_dir` the engine stops at start-up (`CalibrationGateError`: no record for `jev-1.14.0`); with the core's default catalog it stops too (the model is not priced). Both are tested.

## Refitting the records

Paid, one call per labelled line (64 calls a model, about 21,000 to 34,000 input tokens, well under $0.01). Run the gateway on loopback with the keys in its environment only, ask the model, then remove the gateway. For `gemini-decision-2`, pass `-e OPENROUTER_API_KEY` too, give `--model gemini-decision-2`, and wrap the client: `{"adapter": "decisions-keys", "options": {"client": <the decisions-api selection below>}}`.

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

The live transition-check test runs on all three bindings against the same gateway: `MRG_TRANSITION_LIVE_URL=http://127.0.0.1:4794 uv run pytest services/engine/tests/live/test_live_transition_check.py -s`.
