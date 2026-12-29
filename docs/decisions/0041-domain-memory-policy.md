# 0041: the domain memory policy

As of 2026-12-28. Subphase 4.2. Stacked on 4.1 (record 0040, PR #34, unmerged while CI is blocked).

## Context

Architecture 7.5 gives each domain a `MemoryPolicy` that decides what to distill, how to derive the memory scope and how recalled items render, while "the core owns storage and timing, and the domain owns meaning". Plan 4.2 asks for the data-science policy (scope: the schema hash from 1.3, the content hash on each item, `--dataset-id` as an override) built on GOVERNOR's `designs/cross-run-memory.md`, and a minimal policy for `example`. GOVERNOR never implemented that design (no `compute_dataset_id` or `plan_from_history` exists in its code), so there is no code to port. Record 0040 left the scope claim at `<domain>:<fingerprint>` until 4.2 added a scope to `Proceed`.

## Decision

1. **A core interface, `governor_core.memory_policy.MemoryPolicy`**, with four pure methods: `priming_query(phase, goal)`, `distill_phase(PhaseMemoryContext)`, `distill_run(RunMemoryContext)` and `render(phase, recalled, scope)`. Pure means no tool calls and no I/O: the engine (4.3) decides when to call them, recalls through the gateway, and sends the facts through its outbox. `NullMemoryPolicy` (recall, distill and render nothing) is the null object, as memory fails open. `DomainPack.memory_policy()` returns it; `StubDomainPack` defaults to the null one.

2. **The scope comes back from preflight**, on `Proceed.memory_scope` (`governor_core.memory.MemoryScope`: `key`, `source_hash`), not from a `MemoryPolicy` method, because only preflight sees the run's inputs (for data science, `inspect_dataset`'s result). Each domain's memory module owns the derivation function its preflight calls. The engine puts `<domain>:<key>` in every phase token's `mem_scope`. **The fingerprint fallback is gone:** a domain whose preflight returns no scope gets no `mem_scope`, so its runs neither recall nor write memories.

3. **Data-science scope:** `schema.<schema_hash>` (ds-tools' hash of the training frame's columns and dtype kinds), or `id.<dataset_id>` when the run passes `dataset_id` (GOVERNOR's `--dataset-id`; now limited to `[A-Za-z0-9._-]{1,128}`, else `bad_parameters`). The prefixes keep an override from ever landing in a schema's scope. `source_hash` is the content fingerprint. The scope ignores the target column and metric.

4. **Facts are deterministic, not an LLM planner.** GOVERNOR's design archived whole runs and asked a model to plan from them. Here the policy builds short facts from typed results: per visit `ds.data_change` (Cleaning and FeatureEngineering: primary-dataset shape changes with the tool's result preview), `ds.model_result` (best target-metric score per model), `ds.pitfall` (one per tool refusal code) and `ds.backtrack` (a visit that did not go forward, with its directive's hypothesis and any exhausted budget); per run `ds.run_outcome` and `ds.best_recipe` (`best_config`). Each fact names its run in its text and carries run, phase, visit and trigger in `evidence` (the design's mandatory provenance). A planner call per run is a later option that needs no interface change.

5. **Rendering frames every recalled text as memory.** Items whose `source_hash` matches the run's come first, under a fixed instruction for "this exact data"; the rest follow under one for "a different dataset with the same columns" (or "the same dataset id"). Each item is its own `Source.MEMORY` section. `check_rendered` raises if any recalled text (whole, or any line of eight or more characters) reached an instruction or gate section; the domain contract suite runs it on every pack, and 4.3's engine should run it on every render.

6. **`MemoryFact` validates against memory-service's limits** (kind pattern, 4000 characters, evidence keys and size), which moved into `governor_core.memory` as constants that memory-service now imports, so a policy's mistake fails in the engine instead of as a write the outbox retries for ever.

7. **The example policy** scopes by a hash of the normalized topic, records a backtrack and the run outcome, and renders the same subject first.

## Consequences

- **4.3** calls `priming_query` and `render` (then `check_rendered`) at phase start, `distill_phase` after `on_phase_end` with the final trigger and directive, and `distill_run` after `finalize` with its `domain_outcome`; it parses `recall_memory`'s `items` as `RecalledMemory` and adds the scope, source hash and idempotency key to each `MemoryFact`.
- The DS facts read worker events (untrusted). That is acceptable for memories, which are untrusted anyway and screened on write (G5) and read (G1), but a forged event can plant a false fact. 6.5's classifier and 5.6's triage are the controls.
- Facts about data quirks (GOVERNOR's sentinel example) reach memory only as the cleaning tool's result preview; a structured field in ds-tools' cleaning results would make them sharper.
