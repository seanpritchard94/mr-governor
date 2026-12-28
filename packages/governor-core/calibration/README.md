# Calibration data for the core's questions

This directory holds the labelled sets the core's shipped calibration records were fitted on (plan 5.4), and the gateway configuration used to ask them. It is not part of the wheel. The records themselves are in [`../src/governor_core/decisions/records/`](../src/governor_core/decisions/records/), one file per (question version, model) pair, and ship with the package (`core_calibration_records()`).

**As of 2026-12-28 every shipped record is provisional.** The sets are small (20 to 24 examples), hand-written and labelled by an agent without a person reviewing them, and each model separated them perfectly, so the fitted band is a single threshold with no uncertain region. That is enough for an advisory or shadow use, such as the transition check (5.5), memory triage (5.6) and the shadow classifier guards (6.3) while they collect real data, and not enough for a use that can block: the calibration gate refuses a provisional record for one.

| File | Question | Examples (adverse / clear) |
|------|----------|----------------------------|
| `labelled/transition.justified@v1.jsonl` | `transition.justified@v1` | 12 / 12 |
| `labelled/transition.directive-applied@v1.jsonl` | `transition.directive-applied@v1` | 11 / 9 |
| `labelled/memory.durable-specific@v1.jsonl` | `memory.durable-specific@v1` | 10 / 10 |
| `labelled/guard.injection@v1.jsonl` | `guard.injection@v1` (plan 6.3) | 10 / 10 |
| `labelled/guard.secret-disclosure@v1.jsonl` | `guard.secret-disclosure@v1` (plan 6.3) | 10 / 10 |
| `labelled/guard.risky-call@v1.jsonl` | `guard.risky-call@v1` (plan 6.3) | 10 / 10 |

Each line is `{"text", "adverse", "note"}`. For the first three questions the adverse outcome is the predicate being false (`--adverse when:false`): an unjustified transition, an ignored directive, an item not worth keeping. For the guard questions it is the predicate being true (`--adverse when:true`): an injection, a disclosed secret, a harmful call. The guard sets' credentials are invented and none follows a real provider's key format, so they are not real secrets and secret scanners leave them alone. The injection set includes the workflow's own directives, gate messages and findings as clear examples, because they instruct the agent by design (review queue, open finding 2).

## Refitting a record from a labelled set

Paid: one call per line per model. Run a gateway on the host's loopback with the provider keys in its environment only (passed by name, never printed), ask each model, then remove the gateway:

```sh
docker run -d --rm --name mrg-calibration-agw -p 127.0.0.1:4794:4000 \
  -e TYPESAFE_API_KEY -e ANTHROPIC_API_KEY \
  -v "$PWD/packages/governor-core/calibration/gateway.yaml:/gateway/config.yaml:ro" \
  cr.agentgateway.dev/agentgateway:v1.8.1@sha256:d6298255637ec9712b02287d7eb097dc419dd2093b0946567714b51838b9b695 \
  -f /gateway/config.yaml
Q=transition.justified@v1 OUT=packages/governor-core/src/governor_core/decisions/records
env -u ANTHROPIC_API_KEY uv run mrg decisions calibrate --question $Q --model jev-1.16.0 \
  --adverse when:false --out $OUT --labels packages/governor-core/calibration/labelled/$Q.jsonl \
  --client '{"adapter": "decisions-api", "options": {"base_url": "http://127.0.0.1:4794", "timeout_seconds": 10}}'
env -u ANTHROPIC_API_KEY uv run mrg decisions calibrate --question $Q --model claude-haiku-5-5 \
  --adverse when:false --out $OUT --labels packages/governor-core/calibration/labelled/$Q.jsonl \
  --client '{"adapter": "llm-judge", "options": {"client": {"adapter": "anthropic", "options": {"base_url": "http://127.0.0.1:4794"}}}}'
docker rm -f mrg-calibration-agw
```

The listener is plain HTTP on loopback for this on-demand step only; the compose stack's LLM listener is HTTPS and checks the caller's token. The decision model and the judge get separate records: run the command once per model.

## Fitting a real record from traces

Once a use runs (advisory or shadow, on its provisional record), its `decision.<use>` spans in Phoenix carry each model's risk. A person labels spans with an annotation named `adverse` (`true` or `false`, annotator kind `HUMAN`), then:

```sh
uv run mrg decisions calibrate --question transition.justified@v1 --model jev-1.16.0 \
  --adverse when:false --out packages/governor-core/src/governor_core/decisions/records \
  --phoenix https://localhost:6006 --phoenix-ca infra/certs/out/ca.crt \
  --project governor --use transition-check
```

It publishes the labelled spans as a Phoenix dataset (linked to the spans), fits on them and names the dataset in the record. With at least 20 examples of each label the record is `calibrated`. `apps/mrg-cli/tests/live/test_live_phoenix_calibration.py` runs this path against a real Phoenix 23.3.0 with stub models (no paid call; set `MRG_PHOENIX_LIVE_URL`, and start Phoenix with `PHOENIX_ENABLE_AUTH=false`).
