# 0027: Ending a visit that cannot finish

**Status:** Accepted (made without a human in the loop; see the review queue, "Fix: finish-rejection runaway") · **Date:** 2026-12-28 · **Follows:** record 0024 (7.4)

## Context

Record 0024 found a runaway on the Pydantic AI runtime. A Cleaning visit backtracked to EDA with a directive whose required tools EDA cannot call (`cleaning/replace_values`, `tuning/grid_search`, names that are not even tools). EDA declares only `success`, and both runtimes reject a success that comes before the directive's required tools, so the visit had no way to finish. No core gate counted a rejected finish call. The reference runtime escaped because the model eventually answered in prose and `SilenceGate` ended the visit; Pydantic AI, with the finish tool as its only output, sent `tool_choice: any`, so the model resent the same finish call until Pydantic AI's retry headroom (100) or the watchdog stopped it ($0.31 and $0.20 in two of three runs).

The root cause is shared: an impossible directive, and a rejection no gate counts. Record 0024 recommended three changes; this record makes all three. They change how a scenario can run (a visit can now end through a new gate, and a directive can reach its phase cut down), so plan section 2 asks for a record.

## Decision

1. **A core gate counts rejected finish calls** (`governor_core.gates.RejectedFinishGate`). Each runtime counts the finish calls it rejects in a row (for arguments that do not parse, an undeclared trigger, or a success before the directive's required tools) and shows the count to the gates as `GateContext.finish_rejections`; a tool call that succeeds resets it, a failed one does not. The gate reads the count at `before_model`, so once three are rejected the visit ends before another model call is paid for. It is the fourth of the core's generic gates and runs after `InvalidTriggerGate`, which still decides a run of undeclared triggers on the call that completes it.
   - **Its exit is the domain's choice.** `LifecycleSchema.rejected_finish_triggers` is an order of preference, chosen as `budget_exhausted_triggers` is; unset, the gate exits with the phase's budget-exhausted trigger, the trigger every other generic gate uses for a stuck visit (the visit's failure exit). Neither shipped domain sets it. For a phase that declares only `success` (EDA), that exit is `success`, as GOVERNOR's `_choose_stuck_exit_trigger` chose.
   - `GateContext` gains a field with a default, so existing gates and callers are unchanged (the hooks interface is otherwise as frozen in 0.4).
2. **The engine fits a directive to the phase that receives it.** On a backtrack the engine cuts the directive's `required_tools` to the tools the target phase's role can call (`BacktrackDirective.required_within`) and logs what it dropped. The hypothesis, the rationale and the forbidden tools are kept, so the token's `deny` claim is unchanged. The emitting visit's record keeps the directive as the model wrote it. Rewriting was chosen over refusing (rejecting the emitting finish call): the engine, not the runtime, knows the target phase's tools, and a refusal would cost the emitting visit more turns for a mistake the engine can correct.
3. **The Pydantic AI adapter accepts a text answer and re-prompts it.** The agent's output is the finish tool plus a `TextOutput` whose function never returns a finish: it raises `ModelRetry` with the reference runtime's re-prompt ("Please call a tool or signal_transition to proceed."). With text allowed, Pydantic AI 2.84 resolves `tool_choice` to `auto` (`models/_tool_choice.py`: `auto` when direct output is allowed, else `required`), so the model may fall silent and `SilenceGate` ends the visit as on the reference runtime. The finish contract is unchanged: a run still ends only on an accepted finish call, a gate's exit or a budget. The adapter's re-prompt text, which gates see in the conversation, is now the reference runtime's too.

## Evidence

- Unit and contract tests, through the real runtime path on both runtimes (the runtime loop contract, `AgentLoopContract`): the 7.4 runaway (a required tool the phase lacks, the model resending `success`) ends through `RejectedFinishGate` after three model calls; a successful tool call resets the count and a failed one does not; a text answer is re-prompted, never taken as a finish; three silent turns end through `SilenceGate`. The worker's own gates (`VisitWiring.hooks`, over HTTP to the worker) end such a visit with the domain's chosen trigger, or the stuck one. The engine (`services/engine` workflow tests) hands a backtrack's directive to its phase with the unreachable tools cut. The Pydantic AI request on the Anthropic wire carries `tool_choice: {"type": "auto"}` and the re-prompt (`test_wire.py`).
- The parity suite (all scenarios, both runtimes) passes unchanged: no ported scenario's directive names a tool its target phase cannot call, and none rejects three finish calls in a row.
- Live: the failing case, a Titanic data-science run on Pydantic AI through the compose stack and the real gateway (`make live-test MRG_RUNTIME=pydantic-ai`); the result is in the review queue entry and the PR.

## Consequences

- A visit that cannot finish ends after at most three rejected finish calls, on any runtime, whatever the lifecycle's budgets. A domain whose phases are meant to try harder can raise nothing today (the limit is the core's, as for the other generic gates); it can only choose the exit.
- A directive never binds a phase to a tool it cannot call. The receiving prompt lists only the tools that remain; a directive cut to nothing still carries its hypothesis and forbidden tools.
- On Pydantic AI the model may now answer in text, which costs a turn like any re-prompt; `SilenceGate` bounds it at three in a row.
- The model still sees Pydantic AI's own framing around the re-prompt (its retry part), which the open finding on harness text (record 0003) already covers.
