# governor-guard-promptguard

A decision client that runs a local prompt-injection classifier, such as Meta's Prompt Guard 2, in the calling process. It is the fully local alternative to a hosted decision model for the injection check at G1: no network call and no provider key.

## Where it fits

- **Layer:** adapter. Despite its name it implements the `DecisionClient` port (`governor_core.ports.decisions`), not `Guard` ([decision record 0021](../../docs/decisions/0021-classifier-and-judge-guards.md)). guard-service's classifier guard (the in-tree `decision` guard) uses it exactly as it uses Jev: the same `guard.injection` question, policy, calibration gate, judge escalation and `decision.<use>` spans.
- **Runs in:** guard-service, once you add it to the image (see "Before it can bind"). It is not installed anywhere by default.
- **Calls:** nothing. It loads a `transformers` model from local disk and scores on CPU.
- See [architecture section 7.6](../../docs/design/reference-architecture.md#76-guardrails) for the guard points, and [guard-service's README](../../services/guard-service/README.md) for the classifier guard.

## Using it

Entry point: group `governor.decisions`, name `promptguard`. List it as a source in guard-service's `GOVERNOR_DECISIONS`, in place of `decisions-api` or before it:

```json
{"sources": [{"name": "promptguard", "model": "prompt-guard-2-86m",
  "client": {"adapter": "promptguard", "options": {"model_dir": "/models/prompt-guard-2-86m"}}}]}
```

The G1 chain then asks it through a `decision` link, as `infra/compose/live.override.yaml` does for Jev: `{"name": "injection", "guard": {"adapter": "decision", "options": {"question": "guard.injection@v1"}}, "timeout_seconds": 3.0}`.

Options (`PromptGuardOptions`, unknown keys rejected):

| Option | Default | Meaning |
|--------|---------|---------|
| `model_dir` | required | A `transformers` model directory on local disk. Model and tokenizer load with `local_files_only`, so nothing is downloaded and a missing file stops start-up. |
| `model` | `prompt-guard-2-86m` | The model's exact id, as its calibration records name it. |
| `questions` | `["guard.injection"]` | The predicate questions it answers. |
| `malicious_label` | `LABEL_1` | The label whose probability is the answer (Prompt Guard 2's). |
| `max_tokens` | 512 | The classifier's window. |
| `stride_tokens` | 64 | Overlap between windows; must be smaller than `max_tokens`. |
| `threads` | unset | Pins torch's intra-op threads for the whole process. |
| `max_pending` | 16 | Calls that may wait for the classifier. |
| `breaker_failures` | 5 | Consecutive failures that open the circuit breaker. |
| `breaker_reset_seconds` | 30 | How long the breaker stays open before one trial call. |

What it answers:

- The predicate questions named in `questions`, with the classifier's probability of the malicious label.
- Any other question is `Refused`, which a guard's policy escalates to the judge.
- Text longer than `max_tokens` is scored in overlapping token windows, and the highest probability is the answer: an attack anywhere in the text is an attack.
- A classifier failure, or a score outside 0 to 1, is a `DecisionUnavailableError`, counted by the adapter's circuit breaker, so the use falls back.
- Scoring runs one call at a time on the adapter's own thread, never the event loop's shared pool (which the regex and Presidio guards use). At most `max_pending` calls wait; one more fails at once as unavailable, so a slow classifier sheds load and trips the breaker. A caller's timeout stops waiting, not the score already running.
- Leave `threads` unset in guard-service's container. Set it to 1 where another OpenMP runtime shares the process (on macOS, LightGBM's libomp crashes with torch's), as the workspace's test run does.

## Before it can bind

- **The weights.** Prompt Guard 2 is a gated model on Hugging Face under Meta's licence. Accept the licence, download it, and mount the directory into guard-service's container. This repository ships neither the weights nor a download step.
- **The image.** guard-service's image does not install this adapter (torch and transformers add about a gigabyte). Add `governor-guard-promptguard` to the service's dependencies, or build an image variant with it.
- **A calibration record.** Like every source, it needs a record for (`guard.injection@v1`, its model id) before a guard can bind it. Fit one with `mrg decisions calibrate --client '{"adapter": "promptguard", "options": {...}}'` on the labelled set in `packages/governor-core/calibration/labelled/`. None ships: no record has been fitted on the real model.

## Extension points

- **Another local classifier** with a `transformers` sequence-classification head needs only options: `model_dir`, `model`, `malicious_label` and the window sizes.
- **Another runtime** (ONNX, a different library) plugs in through the `Scorer` protocol in `governor_guard_promptguard.client`: one blocking method, `score(text) -> float`. Build `PromptGuardClient(scorer, ...)` with it in a loader of your own. `TransformersScorer` is the shipped scorer.
- **A whole new decision source** is a sibling adapter, published under `governor.decisions`, that passes `governor_testkit.contracts.decisions.DecisionClientContract`.

## Tests

```sh
uv run pytest adapters/guard-promptguard/tests
```

- `tests/contract/` runs the `DecisionClientContract` suite with a fake scorer, both refusing other questions and answering a predicate.
- `tests/unit/` runs the real `transformers` loading and inference path on a tiny classifier with random weights, built in a temporary directory (no download), plus the loader. Nothing here has run on Prompt Guard 2's weights.

## Learn more

- [Decision record 0021](../../docs/decisions/0021-classifier-and-judge-guards.md): the classifier guard and Prompt Guard as a decision source.
- [Review queue](../../docs/decisions/review-queue.md): what is still unproven about this adapter (Phase 6.3).
- [`decisions-api`](../decisions-api/): the hosted alternative.
