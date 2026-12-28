# governor-guard-promptguard

A `DecisionClient` adapter (`governor.decisions` entry point `promptguard`) on a local prompt-injection classifier, such as Meta's Prompt Guard 2: the fully local alternative to the decision model at G1 (architecture 7.6, plan 6.3, [decision record 0021](../../docs/decisions/0021-classifier-and-judge-guards.md)).

It is a decision source, not a guard of its own, so guard-service's classifier guard uses it exactly as it uses Jev: the same `guard.injection` question, policy, calibration gate, judge escalation and `decision.<use>` spans. List it as a source in `GOVERNOR_DECISIONS`, in place of `decisions-api` or before it.

## What it answers

- The predicate questions named in `questions` (default `guard.injection`), with the classifier's probability of the malicious label (`malicious_label`, Prompt Guard 2's `LABEL_1`).
- Any other question is refused (`Refused`), which a guard's policy escalates to the judge.
- Text longer than `max_tokens` (512) is scored in overlapping token windows (`stride_tokens`, 64), and the highest probability is the answer.
- A classifier failure is a `DecisionUnavailableError`, counted by the adapter's circuit breaker, so the use falls back.
- Scoring runs one at a time on the adapter's own thread, never the event loop's shared pool (which the regex and Presidio guards use). At most `max_pending` (16) calls wait; one more fails at once as unavailable, so a slow classifier sheds load and trips the breaker. A caller's timeout stops waiting, not the score.
- `threads` pins torch's intra-op threads for the process. Leave it unset in guard-service's container; set it to 1 where another OpenMP runtime shares the process (on macOS, LightGBM's libomp crashes with torch's), as the workspace's test run does.

## Options

```json
{"adapter": "promptguard", "options": {"model_dir": "/models/prompt-guard-2-86m", "model": "prompt-guard-2-86m"}}
```

`model_dir` is a `transformers` model directory on local disk. Nothing is downloaded: the model and tokenizer load with `local_files_only`, so a missing file stops start-up. `model` is the exact id its calibration records name.

## Before it can bind

- **The weights.** Prompt Guard 2 is a gated model on Hugging Face under Meta's licence. Accept the licence, download it, and mount the directory into guard-service's container. This repository ships neither the weights nor a download step.
- **The image.** guard-service's image does not install this adapter (torch and transformers add about a gigabyte). Add `governor-guard-promptguard` to the service's dependencies, or build an image variant with it.
- **A calibration record.** Like every source, it needs a record for (`guard.injection@v1`, its model id) before a guard can bind it, fitted with `mrg decisions calibrate --client '{"adapter": "promptguard", "options": {...}}'` on the labelled set in `packages/governor-core/calibration/labelled/`. None ships: no record has been fitted on the real model (review queue, Phase 6.3).

## Tests

`tests/` run the client against the `DecisionClient` contract with a fake scorer, and run the real `transformers` loading and inference path on a tiny classifier with random weights, built in a temporary directory (no download). Nothing here has run on Prompt Guard 2's weights.
