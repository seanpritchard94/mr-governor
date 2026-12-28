# The second decision binding: jev-1.14.0 (plan 5.7)

This directory binds a second decision model, TypeSafe's `jev-1.14.0`, with configuration and calibration records only. No code in the core, an adapter or a service changes to use it ([decision record 0025](../../docs/decisions/0025-second-decision-binding.md)). It is not an image; the files are read by the engine (or any decision caller) and by an on-demand calibration gateway.

| File | What it is |
|------|------------|
| `model-catalog.yaml` | A deployment model catalog: the core's default, unchanged, plus `jev-1.14.0` (priced from TypeSafe's models page). The catalog is the only price list, so every reader of a catalog names this file. `services/engine/tests/unit/test_second_binding.py` fails if the copy drifts from the default (its entries, `as_of` and `source`). |
| `records/` | Calibration records for `jev-1.14.0` on the core's three questions, fitted live on 2026-12-28 from the same labelled sets as the core's records (`packages/governor-core/calibration/labelled/`). All provisional. |
| `gateway.yaml` | The calibration gateway (`packages/governor-core/calibration/gateway.yaml`) with one more route, `jev-1.14.0` to TypeSafe. A deployment's LLM listener needs the same route. The same test fails if it drifts from the core's. |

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

Without `calibration_dir` the engine stops at start-up (`CalibrationGateError`: no record for `jev-1.14.0`); with the core's default catalog it stops too (the model is not priced). Both are tested.

## Refitting the records

Paid, one call per labelled line (64 calls, about 34,000 input tokens, well under $0.01). Run the gateway on loopback with the keys in its environment only, ask the model, then remove the gateway:

```sh
docker run -d --rm --name mrg-calibration-agw -p 127.0.0.1:4794:4000 \
  -e TYPESAFE_API_KEY -e ANTHROPIC_API_KEY \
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

The live transition-check test runs on both bindings against the same gateway: `MRG_TRANSITION_LIVE_URL=http://127.0.0.1:4794 uv run pytest services/engine/tests/live/test_live_transition_check.py -s`.
