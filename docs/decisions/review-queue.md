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
12. **Guard provenance.** The engine registers the hash of every prompt section it builds for a visit, labelled instruction or data. G1 trusts registered instructions and assistant turns G3 already screened, and screens everything else. Text the worker writes itself (gate messages) is not screened at G1, on the reasoning that a compromised worker can steer its own model anyway and the gateway bounds it.
15. **Jobs are scoped to the run, not the phase visit.** An earlier round tied jobs to the token's `sub`, which needed token validation in every tool server before tokens exist (Phase 1). The run's container is already reachable only with that run's tokens, and the engine cancels unfinished jobs whenever a visit ends.
16. **First-party images are listed offline for the catalog** (a list-tools entrypoint), with the launcher starting them only by approved digest. Long-lived services such as memory-service are compared live at preflight like third-party targets.
17. **The resample directive rule moves entirely into `EnginePolicy.on_phase_end`** and applies to every exit, as in GOVERNOR. Tools record refusal codes in the ledger with a sequence number, a small change to ds-tools.
18. **Restart from a named phase** (GOVERNOR's `--restart-from`) is in the run API and `mrg-cli`, which an earlier draft of the plan omitted.
13. **Two new subphases in the plan:** 1.9 (run launcher and run store) and 1.10 (minimal `example` domain), so the plan has 54 subphases.
14. **A per-PR policy suite** runs the compiled agentgateway configuration in one container, whenever policy inputs change.

## Process

1. **Review rounds on PR 1.** On your instruction, the design PR got three more review-and-fix rounds after round 3, then merged whatever the final review said. Findings left open by the last round are listed under "Open review findings" below.

## Open review findings

(Filled in when PR 1 merges.)
