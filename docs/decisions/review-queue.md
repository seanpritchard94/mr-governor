# Decisions to review

Claude made these decisions while working on its own (from 2026-12-27). Each one was the best call available at the time, but a human should confirm or reverse it. Newest entries go at the bottom of each section.

## Design PR (seanpritchard94/mr-governor#1)

The architecture was approved before review. These changes came from review rounds after approval:

1. **Phase visits are bounded outside the worker.** Token refresh stops at the visit's deadline or when the budget the gateway recorded for the token's `sub` is spent (the new `CallLog` port). Where agentgateway supports per-`sub` limits, the policy compiler also emits them.
2. **Audit comes from the gateway's access log**, not from worker events, which are checked against it.
3. **Pinned tool catalog.** `mrg catalog approve` is its only writer, using a short-lived `catalog` token held only by the engine. First-party targets are pinned by image digest. Third-party targets are re-checked at every phase visit.
4. **One ds-tools container per run, started by the engine** through a new `ToolServerLauncher` port (Docker Engine API in compose). The engine therefore has access to the container runtime. Calls are routed and authorized by the token's `run_id`.
5. **The engine never parses the dataset.** ds-tools loads it at start, and `EnginePolicy.preflight` reads engine-only inspection tools, then seeds the run's configuration through an engine-only tool.
6. **New ports:** `ToolServerLauncher`, `RunStore` (run records and artifacts, in GOVERNOR's `results/<run>/` and `checkpoints/<fingerprint>/` layout), and `CallLog`.
7. **`EnginePolicy`** (from GOVERNOR's `ClientPolicy`) holds the DS between-phase actions and pre-run checks. It declares its tools, the engine role is built from them, and a 403 on an engine call fails the run.
8. **Budget exhaustion** ends a visit with a lifecycle-ordered trigger (DS keeps GOVERNOR's `data_issue`, then `below_threshold`; EDA can still only end in `success`). The engine builds the backtrack directive.
9. **Goal-dependent tools** (`$goal.modeling_tools`) expand into one plain role per goal in the lifecycle loader. The per-phase goal-to-role map was dropped.
10. **Memory scope** is the schema hash, as in GOVERNOR's `designs/cross-run-memory.md`, with the content hash recorded on each item and a `--dataset-id` override.
11. **Personal data** is redacted in memory-service from Phase 4 (Presidio), before G5's classifier exists. G5 redaction enforces from the start, against the general shadow-mode-first rule.
12. **Guard provenance.** G1 treats only the domain pack's pinned static prompt sections as instructions. Everything else is screened as untrusted.
13. **Two new subphases in the plan:** 1.9 (run launcher and run store) and 1.10 (minimal `example` domain), so the plan has 54 subphases.
14. **A per-PR policy suite** runs the compiled agentgateway configuration in one container, whenever policy inputs change.

## Process

1. **Review rounds on PR 1.** On your instruction, the design PR got three more review-and-fix rounds after round 3, then merged whatever the final review said. Findings left open by the last round are listed under "Open review findings" below.

## Open review findings

(Filled in when PR 1 merges.)
