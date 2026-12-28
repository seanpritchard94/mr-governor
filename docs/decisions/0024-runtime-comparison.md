# 0024: The reference runtime and the Pydantic AI runtime, compared

**Status:** Accepted (made without a human in the loop; see the review queue, Phase 7.4) · **Date:** 2026-12-28 · **Subphase:** 7.4 · **Evidence as of:** 2026-12-28

## Context

Plan 7.4 asks for a few live scenarios on both shipped runtimes, compared on cost, turns, outcome and trace quality, with the result written up as a decision record. The brief for this subphase adds tokens, failure modes and code size. Both runtimes sit behind the same `AgentRuntime` port (records 0016 and 0003), share the visit's `ToolSession` (one MCP client, token refresh, denial classification and job polling), run the same gates and the same finish rules, and are metered by the same budget breaker. What differs is the loop: the reference runtime's own (`packages/governor-runtime`), or Pydantic AI 2.84's agent graph (`adapters/runtime-pydantic-ai`).

## What was run

Every run went through the compose stack and the real agentgateway v1.8.1, with the provider key in the gateway's container only (`make live-up`, record 0020), on `claude-haiku-5-5`, switched between runtimes with `MRG_RUNTIME` (record 0016, 7.3). Cost is the gateway's own access-log usage priced by the core's catalog; on every completed run it equalled the gateway's `agw.ai.usage.cost.total` and the engine's inline metering to the micro-dollar. In all, $0.84 of live spend (the ledger's 7.4 line).

- **Parity:** the 19 in-process and over-HTTP parity tests (all 17 scenarios, the restart pair, three over HTTP) on both runtimes, and the runtime loop contract (16 tests each).
- **Example domain:** 6 runs on the reference runtime and 3 on Pydantic AI (topic "Tides", three facts).
- **Data science:** 3 runs per runtime on the Titanic data (target `Survived`, metric `balanced_accuracy`), each with a watchdog that cancels a run past its cost cap ($0.30, then $0.20).

The live smoke test now writes one report per run with the runtime, the visit path, turns, tool errors, gate exits and a Phoenix trace summary (`apps/mrg-cli/tests/live/test_live_smoke.py`), and checks that the worker runs the runtime `MRG_RUNTIME` names.

## Results

### Scripted (no model)

| | Reference | Pydantic AI |
|---|---|---|
| Parity tests passed | 19 of 19 | 19 of 19 |
| Parity wall time (dominated by ds-tools jobs) | 310 s | 312 s |
| Loop contract | 16 of 16, under 5 ms a visit | 16 of 16, about 20 ms a visit |
| Import time of the runtime module | 0.3 s | 3.3 to 4.3 s |

Same scripts, same tool calls, same outcomes and assertions: on scripted visits the two are indistinguishable except for Pydantic AI's start-up cost, which a worker pays once.

### Live, example domain (all `terminal_success`)

| | Reference (6 runs) | Pydantic AI (3 runs) |
|---|---|---|
| Model calls | 6 to 7 (12 to 13 in the two runs that backtracked once from Write) | 6 each, no backtrack |
| Output tokens a run (no backtrack) | 802 to 868 | 651 to 667 |
| Cost a run | $0.00065 to $0.00073 (to $0.0017 with a backtrack) | $0.00063 to $0.00084 |
| Traces in Phoenix a run | 8 (one per tool span, plus the run's) | 1 |
| Tool spans under their phase span | 0 of 7 | 7 of 7 |

### Live, data science

| Run | Outcome | Model calls | Visits | Tool calls (errors) | Output tokens | Cost | Best balanced accuracy | Gate exits |
|---|---|---|---|---|---|---|---|---|
| Reference 1 | `global_stagnation` | 119 | 26 | 96 (17) | 47,731 | $0.1035 | 0.826 | SilenceGate x2 |
| Reference 2 | `terminal_success` | 101 | 24 | 108 (17) | 35,315 | $0.0730 | 0.812 | ConsecutiveErrorsGate |
| Reference 3 | `global_stagnation` | 98 | 26 | 101 (21) | 38,807 | $0.0688 | 0.817 | ConsecutiveErrorsGate |
| Pydantic AI 1 | `global_stagnation` | 109 | 24 | 103 (18) | 26,954 | $0.0727 | 0.825 | none |
| Pydantic AI 2 | cancelled at $0.311 | 172 | 12 and a runaway | | | $0.311 | | none |
| Pydantic AI 3 | cancelled at $0.202 | 131 | 8 and a runaway | | | $0.202 | | none |

On the runs that ended on their own, the two runtimes cost about the same per model call ($0.0007 to $0.0009, 15,500 to 17,500 prompt tokens a call, two thirds to three quarters of them read from the cache), reached the same metric (0.81 to 0.83, against a 0.80 target), and took the same backtracking paths (Haiku 5.5 cycles between Modeling, Tuning, Evaluation and FeatureEngineering until the stagnation guard ends the run). Pydantic AI's model wrote about a third fewer output tokens: it can only answer with tool calls (below). Each runtime's audit reconciled with the gateway on every run (no omitted or invented call).

Trace quality: on Pydantic AI each run is one trace in Phoenix and every tool span is a child of its visit's phase span (106 of 106 on the completed run). On the reference runtime every tool span starts its own trace (103 to 109 traces a run, none nested), until 3.4 propagates context. Neither runtime puts a span for the model call itself into Phoenix.

### The failure mode that separates them

Both cancelled Pydantic AI runs failed the same way, in an EDA visit right after a Cleaning visit that backtracked with `data_issue`:

1. The Cleaning visit's directive named required tools the EDA phase cannot call, some not tools at all (`cleaning/replace_values`, `tuning/grid_search`, `ds-tools/fit_random_forest`). The engine passes the directive on as it is.
2. EDA declares one trigger, `success`. Both runtimes reject a `success` that skips a directive's required tools and ask again, so the visit has no way to finish.
3. No core gate counts a rejected finish call: `ConsecutiveErrorsGate` skips them by design (a rejected finish never reaches `after_tool`, as in GOVERNOR), and `InvalidTriggerGate` counts only undeclared triggers. The data-science lifecycle sets no turns budget and no visit deadline.
4. On the reference runtime the model is free to answer in prose, so after a few rejections it does, and `SilenceGate` ends the visit after three silent turns; or it calls tools it lacks, and `ConsecutiveErrorsGate` ends it. Seen four times in three reference runs, each ended within 3 to 16 turns for at most $0.02.
5. **Pydantic AI forces a tool call on every turn.** With a tool output and no text output, it sends Anthropic `tool_choice: {"type": "any"}` (checked against the request body Pydantic AI 2.84 builds); the reference runtime sends none, so the model may answer in text. Under forced tool use the model cannot go silent, so `SilenceGate` never fires: it re-sent the same finish call (identical 187-token and 161-token answers) until Pydantic AI's retry headroom of 100 ended the visit as `turns` exhausted (run 2: 104 turns, $0.257 in one visit) or the watchdog cancelled the run (run 3).
6. Both runtimes cache only the system text and the tool definitions, so a long visit pays full price for its growing history: in the runaway, cache reads stayed at 4,875 tokens while the prompt grew to 46,000.

So the root cause is shared (an impossible directive, and a rejection no gate counts); the reference runtime escapes it through a gate that forced tool use disables. Offline, both runtimes reject an unparsable or undeclared finish call with the same words, and both loop on a script that keeps sending one.

### Code size

Code lines exclude blank lines, comments and docstrings.

| | Reference | Pydantic AI |
|---|---|---|
| The loop | `runtime.py` and `finish.py`: 425 | `runtime.py`, `names.py` and `convert.py`: 851 |
| Its model client | `llm-anthropic` (also the judge's): 262 | `model.py`: 118, plus `port_model.py` (drives Pydantic AI from any `ModelClient`, for scripts): 154 |
| Shared | `mcp_session.py`, `jobs.py`, `token_refresh.py`: 421 | the same |
| Tests | 982 | 806 |
| Third-party code | none beyond the Anthropic SDK | `pydantic-ai-slim` 2.84 with `pydantic-graph`, `genai-prices` and `griffelib`, pinned exactly (about 16 MB installed) |

About half of the adapter's loop code exists to make Pydantic AI behave like the reference runtime: the gate hooks, the finish rules and words, the unlisted-tool text, the retry headroom, the budget breaker in place of `UsageLimits`, and the usage and message conversion.

## Decision

1. **The reference runtime stays the default** for the compose stack, the live smoke test and the nightly job. Pydantic AI stays a supported runtime behind the port: it passes the same contract and parity suites, and it proves the port carries a third-party harness (Phase 7's goal).
2. **The Pydantic AI runtime is not recommended for live runs until the runaway is closed.** (Closed by record 0027, which makes all three changes below.) Two changes close it, and the first is the one this record recommends:
   - in the core, for both runtimes: count rejected finish calls (a gate that exits with the stuck trigger after a few in a row, or the runtimes reporting a rejection to `ConsecutiveErrorsGate`), and refuse or trim a directive whose required tools the receiving phase cannot call (or that are not tools), at the finish call that emits it. Either alone would have ended every runaway seen here; both change how ported scenarios run, so they need their own record;
   - in the adapter: let the model answer in text, with a text output that re-prompts as the reference runtime does, so Pydantic AI sends `tool_choice: auto` and `SilenceGate` works on both runtimes.
3. **The comparison is to be repeated** once those land and 3.4 has given the reference runtime nested traces, on more runs than three per runtime: this sample is small and Haiku 5.5's paths vary run to run.

## Consequences

- Nothing in the default path changes. `make live-test` and `make live-smoke` pass `MRG_RUNTIME` on, check that the worker runs that runtime, and write one report per run (`<domain>-<runtime>-<run id>.json`).
- Where Pydantic AI is ahead today (one trace per run, nested spans) is 3.4's job for the reference runtime; where it is behind (forced tool use, its own retry budget, its own model-facing text, ten times the import time and twice the loop code) is the adapter's or Pydantic AI's.
- Neither runtime caches the conversation history; a cache marker on the last message would cut the cost of long visits on both (a follow-up, logged in the review queue).
- 7.1 item 4 (parallel tool calls): Haiku 5.5 asked for several tools in one turn on both runtimes (a Cleaning visit's 7 to 9 tool calls in 4 or 5 turns, say), but the visits are short and ds-tools writes one ledger, so running them one at a time still costs little. Not worth changing.
