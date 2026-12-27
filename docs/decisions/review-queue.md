# Decisions to review

Claude made these decisions while working on its own (from 2026-12-27). Each one was the best call available at the time, but a human should confirm or reverse it. Newest entries go at the bottom of each section.

## Design PR (seanpritchard94/mr-governor#1)

The architecture was approved before review. These changes came from review rounds after approval:

1. **Phase visits are bounded outside the worker.** Token refresh stops at the visit's deadline or when the budget the gateway recorded for the token's `sub` is spent (the new `CallLog` port). Where agentgateway supports per-`sub` limits, the policy compiler also emits them.
2. **Audit comes from the gateway's access log**, not from worker events, which are checked against it.
3. **Pinned tool catalog.** `mrg catalog approve` is its only writer, using a short-lived `catalog` token held only by the engine. First-party targets are pinned by image digest. Third-party targets are re-checked at every phase visit.
4. **One ds-tools container per run, started by the engine** through a new `ToolServerLauncher` port (Docker Engine API in compose). The engine therefore has access to the container runtime. Calls are routed and authorized by the token's `run_id`.
5. **The engine never parses the dataset.** ds-tools loads it at start, and `EnginePolicy.preflight` reads engine-only inspection tools, then seeds the run's configuration through an engine-only tool.
6. **New ports:** `ToolServerLauncher`, `RunStore` and `CallLog`. The `RunStore` departs from GOVERNOR's file layout: run records (`runs/<run>/`), artifacts (`results/<run>/`) and checkpoints (`checkpoints/<run>/`, each recording its fingerprint) are split by run, so ds-tools never mounts run records and concurrent runs never share a checkpoint directory. The ported resume tests change their path assertions to match.
7. **`EnginePolicy`** (from GOVERNOR's `ClientPolicy`) holds the DS between-phase actions and pre-run checks. It declares its tools, the engine role is built from them, and a 403 on an engine call fails the run.
8. **Budget exhaustion** ends a visit with a lifecycle-ordered trigger (DS keeps GOVERNOR's `data_issue`, then `below_threshold`; EDA can still only end in `success`). The engine builds the backtrack directive.
9. **Goal-dependent tools** (`$goal.modeling_tools`) expand into one plain role per goal in the lifecycle loader. The per-phase goal-to-role map was dropped.
10. **Memory scope** is the schema hash, as in GOVERNOR's `designs/cross-run-memory.md`, with the content hash recorded on each item and a `--dataset-id` override.
11. **Personal data** is redacted in memory-service from Phase 4 (Presidio), before G5's classifier exists. G5 redaction enforces from the start, against the general shadow-mode-first rule.
12. **Guard provenance.** The engine registers the text of the instruction sections it writes from trusted inputs, and the guard service removes them from the system text it screens. G1 screens everything else as untrusted, including gate messages and model-written text such as directive rationales, which may raise its false-positive rate; 6.4 measures it before enforcement. Assistant turns are left to G3.
13. **Jobs are scoped to the run, not the phase visit.** An earlier round tied jobs to the token's `sub`, which needed token validation in every tool server before tokens exist (Phase 1). The run's container is already reachable only with that run's tokens, and the engine cancels unfinished jobs whenever a visit ends.
14. **First-party images are listed offline for the catalog** (a list-tools entrypoint), with the launcher starting them only by approved digest. Long-lived services such as memory-service are compared live at preflight like third-party targets.
15. **The resample directive rule moves entirely into `EnginePolicy.on_phase_end`** and applies to backtrack exits, as in GOVERNOR's `_augment_directive_for_l1_refusal`. It reads refusal codes from the worker's tool-call events, an untrusted source, which is acceptable because the rule only steers quality.
16. **Restart from a named phase** (GOVERNOR's `--restart-from`) is in the run API and `mrg-cli`, which an earlier draft of the plan omitted.
17. **Checkpoints are committed by the engine.** ds-tools writes a checkpoint; the engine then records it (phase, fingerprint, goal, hash) in an engine-only index, and only committed checkpoints are used. Older runs' checkpoints for the same fingerprint, goal and phase are pruned, to keep disk use near GOVERNOR's (its `checkpoints/` is about 65 GB).
18. **Job cancellation needs killable child processes.** GOVERNOR's job timeout cannot stop a thread. The plan now runs slow tools in a child process the kit kills, with ledger writes through a handle that closes on cancel. This is a real cost (passing data to and from the child); spike S5 measures it, and the decision may need revisiting.
19. **One image pin, owned by catalog approval.** The domain manifest names only the image repository; the launcher starts only the approved digest; compose and CI approve the image they just built.
20. **Resume is automatic by default**, as in GOVERNOR (`--no-resume` to opt out).
21. **Two new subphases in the plan:** 1.9 (run launcher and run store) and 1.10 (minimal `example` domain), so the plan has 54 subphases.
22. **A per-PR policy suite** runs the compiled agentgateway configuration in one container, whenever policy inputs change.

## Process

1. **Review rounds on PR 1.** On your instruction, the design PR got three more review-and-fix rounds after round 3, then merged whatever the final review said. Findings left open by the last round are listed under "Open review findings" below.

## Open review findings

(Filled in when PR 1 merges.)
