# 0025. The second decision binding: jev-1.14.0, by configuration and records

**Status:** Accepted (made without a human in the loop; the review queue's "Phase 5.7" section lists each judgment call) · **Date:** 2026-12-28 · **Subphase:** 5.7 · **Builds on:** [0004](0004-spike-s4-decision-model.md), [0015](0015-decisions-api-adapter.md), [0018](0018-decision-policies-and-calibration.md), 5.5's transition check (unmerged, PR #48)

## Context

Plan 5.7 asks to bind a second vendor's decision model, to prove that switching takes only configuration and a calibration record (architecture 11; the Phase 5 exit says "a second decision model binds with only configuration and a calibration record"). The run had two provider keys to use, TypeSafe's and Anthropic's, and no account may be created for another. What could be bound:

| Option | Vendor | A decision model? | Runs here? |
|--------|--------|-------------------|------------|
| Another vendor's model on the Decisions API (OpenAI's, Gemini's, or one listed by OpenRouter) | another | yes | no: needs a key this run may not use or create |
| `guard-promptguard` (6.3, PR #54), a local Prompt Guard 2 classifier | Meta, local | yes, but it answers only the injection predicate | no: the weights are a gated download behind a licence acceptance |
| An Anthropic chat model as the first source, through `decisions-llm-judge` | Anthropic | no: it emulates one, and Haiku 5.5 is already bound as the judge | yes |
| `jev-1.14.0` (or `1.13.0`) through `decisions-api` | TypeSafe | yes | yes |

TypeSafe's models page (read 2026-12-28) serves `jev-1.16.0`, `jev-1.14.0` and `jev-1.13.0`, all at $0.042 per million input tokens with free output; `jev-latest` points to 1.14.0 and only 1.16.0 has long-term support. The page warns that tuned thresholds should be checked before switching versions, which is the calibration gate's job.

## Decision

1. **Bind `jev-1.14.0`** through the `decisions-api` adapter. It is the only second *decision model* reachable with the keys this run may use, it meets the Phase 5 exit as written, and it exercises everything a switch needs: a gateway route, a priced catalog entry, a model name in the use's settings and the model's own records. 1.13.0 was passed over because it lacks question types 1.14.0 has. The second *vendor* is not met; see Consequences.
2. **Everything lives in `infra/decisions/`, outside the core:** a deployment model catalog (the core's default unchanged plus `jev-1.14.0`), three provisional records, and a calibration gateway config with the extra route. The model catalog has no include or overlay, so the deployment catalog is a full copy; a unit test fails if it drifts from the default (entries, `as_of` and `source`), and checks that the core's default does not list 1.14.0. Another checks that the gateway config is the core's calibration gateway plus the one route.
3. **The switch is three settings** on the engine's transition check (5.5): the source's `model`, the `model_catalog` file (the engine's and each client's), and `calibration_dir`. No core, adapter or service code changed. Start-up stops without the records (`CalibrationGateError`) or without the catalog (an unpriced model); both are tested through the engine's `wire` with the real adapters.
4. **The records were fitted live** with `mrg decisions calibrate` on the core's labelled sets (the same ones as 1.16.0's records), through agentgateway v1.8.1 on loopback: 64 calls, 34,143 input tokens. Jev 1.14.0 separated every set, so each band is one threshold, but not the same one as 1.16.0's:

| Question | 1.16.0 (lower = upper) | 1.14.0 (lower = upper) |
|----------|------------------------|------------------------|
| `transition.justified@v1` | 0.485 | 0.505 |
| `transition.directive-applied@v1` | 0.29 | 0.175 |
| `memory.durable-specific@v1` | 0.6 | 0.65 |

A unit test asks the same answer (risk 0.495) under each binding: 1.16.0's record flags it, 1.14.0's does not.

## Consequences

- **Live proof (2026-12-28):** the 5.5 live test now runs once per binding, on the in-process example run through the same loopback gateway: every phase span carries a verdict, and every `decision.<use>` span names the bound model and that model's record. On the second Collect visit (entered with a directive it did apply) the two models disagree: 1.16.0 scored the transition clear (risk 0.12, directive risk 0.03); 1.14.0 flagged both (0.68 to 0.72, and 0.31 to 0.34, over two runs). One visit says nothing about accuracy, but it is the kind of drift the gate exists for. 20 Jev calls in all. The compose stack was not used: its LLM listener does not route decision models until 3.3 (PR #56).
- **A second vendor is still unproven.** Through `decisions-api` a vendor is only a gateway provider route, so a second vendor should need the same three settings plus a different `provider` in the gateway config; that is argued, not shown. OpenRouter's decisions route reaches other vendors' models, but agentgateway has no preset for it (record 0004) and this run may not use its key. Listed in the review queue for a person.
- **The deployment catalog is a copy.** A change to the core's default must be copied into it (the test says so). An overlay in the catalog loader would remove the copy, at the cost of a core change; deferred until a second deployment catalog exists.
- **Model routing waits** (plan 5.7's second bullet): the transition check has gathered no calibration data from real runs yet.
- **Nothing blocks on 1.14.0.** Its records are provisional, like the core's, so it can serve advisory and shadow uses only.
