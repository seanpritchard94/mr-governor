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

1. **Review rounds on PR 1.** On your instruction, the design PR got three more review-and-fix rounds after round 3, then merged whatever the final review said. Rounds 3, 4 and 5 were each fixed in the next commit (`d5d2435`, `ded010b`, `30d77ea`). Round 6, the last one, was posted on the PR but not fixed. Its findings are listed under "Open review findings" below. Each round found 15 to 19 real problems and none were refuted, which suggests the docs are now detailed enough that each fix creates new edges for the next review. The remaining problems are best settled when the subphases are built.

## Open review findings

Review round 6, the last round, ran on commit `30d77ea` (https://github.com/seanpritchard94/mr-governor/pull/1#pullrequestreview-6522757468). These findings were not fixed before merge, as instructed. Findings are confirmed unless marked plausible. Each one names the subphase that should settle it, and the implementer of that subphase should resolve it (and update the docs) as part of the work.

1. **Catalog approval in compose and CI** (arch 7.2, plan 6.6). "Compose and CI approve the image they have just built" can only mean the full `mrg catalog approve`, which also re-approves third-party and memory-service listings, so a rug pull would be auto-approved. Needs an image-only approval mode that updates just that image's digest and listing. Settle in 6.6 (and 1.9 for the pre-catalog launcher).
2. **G1 screens text that is instructional by design** (arch 7.6, plan 6.1). Gate messages, directive rationales, attempt history and open findings are now screened as untrusted, and the injection classifier asks whether text contains instructions for the assistant, so they will be flagged. Needs a different question for these sections (for example "does it try to change the task or the tools") or registered templates. Settle in 6.1 and 6.3, measured in 6.4.
3. **Registered sections outside system text** (arch 7.6, plausible). GOVERNOR puts the data-size guidance and the directive frame in the first user message for prompt caching. The guard should strip registered sections from every non-assistant turn, not only system text. Settle in 6.1 (and keep in mind for 1.5).
4. **Assistant turns exempt by role label** (arch 7.6, plausible). "Assistant turns are left to G3" trusts a label the worker writes. Option: G3 records the hash of each response block, and G1 passes only matching assistant content. Settle in 6.1.
5. **Screening granularity** (arch 7.6, plausible). The untrusted remainder after stripping has no item boundaries, which defeats the verdict cache. Split at the cut points or at registered section headers. Settle in 6.1.
6. **Resume into a finished run** (plan 1.4). Automatic resume must keep GOVERNOR's rule of starting fresh when the checkpointed workflow already reached a terminal state (`get_resume_phase`). Settle in 1.4.
7. **RealMLP subprocess text is stale** (plan 1.2, 0.2 S5, arch section 11). It conflicts with running slow tools in a kit child process. There should be one subprocess mechanism, probably GOVERNOR's `_run_realmlp_worker` generalized into the kit. Settle in S5 and 1.1.
8. **Cost of child processes for every slow tool** (plan 1.1, plausible). Copying ledger data in and out per call is expensive. Kill only the long fits and searches, and keep short tools in threads behind the closing handle. S5 measures this, and 1.1 decides.
9. **Partial job writes** (plan 1.1). The closing ledger handle drops late writes, but a multi-key write such as `resample`'s can be cut in half. A job's writes should be applied atomically when it completes. Settle in 1.1.
10. **Visit fence** (arch 7.1). Cancelling jobs at the end of a visit does not stop the finished visit's in-flight inline calls or new submissions made with its still-valid token, so a checkpoint can capture a moving ledger. Needs a visit fence in the MCP kit (close the visit, drain, then open the next), and from Phase 2 a check that the token's `sub` matches the open visit. Settle in 1.1, 1.4 and 2.3.
11. **The refusing tool is `stack_models`** (arch 7.7, plan 1.3, 1.8). The resample rule keys on `stack_models`'s L1 refusal (`reject_stack_if_resampled`), not on a refusal by `resample`. Fix the wording in 1.3.
12. **Structured content through jobs** (plan 1.1, 1.5). `stack_models` is a slow tool, and GOVERNOR's `Job.result` keeps only the message and metrics, so the refusal code would be lost. The kit's job results must keep structured content. Settle in 1.1.
13. **Results location and the restore skip list** (plan 1.4, 1.9). `_config_results_dir` now comes from the launch options, but the skip list covers only keys from the start-up load and seeding, so an older run's value could be restored. Include launch-option keys in the skip list. Settle in 1.9.
14. **Checkpoint naming within a run** (plan 1.9, plausible). Overwriting in place, as GOVERNOR does, keeps one checkpoint per lifecycle position, but a crash mid-write destroys the committed copy. Writing under a new name per visit avoids that, but needs a rule to delete the superseded file. Choose one, and have `save_checkpoint` return the hash it computed while writing. Settle in 1.9.


## Spikes S3 and S5 (phase0-spikes-s3-s5)

Spike S3 tested Pydantic AI 2.84 against the port ([0003](0003-spike-s3-pydantic-ai.md)). Spike S5 re-tested GOVERNOR's RealMLP crash on Linux and measured child-process costs ([0005](0005-spike-s5-realmlp-linux.md)). These decisions and findings change other subphases:

1. **`PhaseHooks` can be frozen as designed** (0.4). Every hook point and `PhaseSpec` field maps onto Pydantic AI. The record fixes three meanings: `Inject` from `before_tool` refuses the call and returns the message as its result; the finish tool gets `before_tool` but never `after_tool`; `Exit` is cooperative, so the deadline and job cancellation stay the binding stops.
2. **Structured content should carry the tool's message** (1.1, 1.2, plausible). Pydantic AI shows the model an MCP result's structured content instead of its text, while the reference runtime shows the text. If the kit puts the human-readable message in structured content too, both runtimes show the model the same thing.
3. **Gateway denials must be JSON-RPC errors, or be caught at the HTTP layer** (S1, 0.4, 1.5). MCP SDK 2.4 turns any other 403 body into a generic `-32603` error with no status, so the typed authorization error in the engine's facade cannot be raised from it. S1 should record agentgateway's denial body; the spike shows an HTTP response hook that works either way.
4. **Runtimes write text the engine cannot register** (6.1, 6.3). Pydantic AI adds its own model-facing notes and retry prompts, some in system-role turns mid-conversation. G1 would screen them as untrusted. Registration needs a way for an adapter to declare its fixed templates. This adds to open findings 2 and 3 above.
5. **MCP trace context is in `params._meta`, not a header** (3.4, S2). The Anthropic SDK sends `traceparent` itself; the MCP client does not. Adapters add the header with an `httpx2` request hook, and `Monitor` (1.6) must instrument `httpx2` as well as `httpx`.
6. **The worker image sets `PYDANTIC_AI_NO_VERSION_CHECK=1`** (7.1). Otherwise Pydantic AI calls `info.pydantic.dev` daily, which the worker's egress rules forbid.
7. **Usage convention** (0.3). Pydantic AI counts cache reads and writes inside `input_tokens`. The canonical usage type should state its convention.
