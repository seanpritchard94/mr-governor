# mr-governor: Implementation Plan

**Status:** Draft · **Implements:** the [reference architecture](reference-architecture.md) (approved 2026-12-27) · **Date:** 2026-12-27

This is a plan, not a status report. What has shipped is in the [README](../../README.md) and the pull requests, and decisions taken while building are in [`docs/decisions/`](../decisions/).

## 1. How to read this plan

The work is split into nine phases. Each is numbered to match a milestone in section 10 of the architecture (Phase 0 is M0, Phase 1 is M1, and so on). Each phase is split into subphases.

- **A subphase** lands as one pull request, or a short series of them, and leaves `main` green. Subphase numbers identify work. They do not set its order: where order matters, the phase says so.
- **A phase** ends with the exit criteria from the architecture and a demo in the compose stack.

Sizes are rough estimates for one engineer: **S** is a few days, **M** one to two weeks, **L** several weeks, **XL** a month or more. Re-estimate once the Phase 0 spikes have answered the unknowns.

## 2. Ground rules for every subphase

- **Definition of done.** A subphase is done when:
  - its tests pass, including the port's contract suite for any adapter;
  - mypy (strict) and ruff are clean, and import-linter passes;
  - each container it touches builds and passes its health check;
  - the docs are updated.
- **Port with tests, file by file.** Code moves from GOVERNOR along with its tests. If domain logic turns up in a generic module, it moves to the domain pack in the same pull request, not later.
- **Ported tests use the testkit's fakes.** GOVERNOR's tests carry about 30 private stubs of its `MCPClient`, LLM client and orchestrator (`_StubMCP`, `MockMCPClient`, `_StubLLM`, `_ScriptedLLM` and others). Those interfaces no longer exist, so the ported tests switch to the fakes in 0.6 rather than bringing new private stubs.
- **The parity suite is the regression oracle.** GOVERNOR has 12 scripted end-to-end scenarios (`tests/e2e/scenarios/`): 11 run in `test_scripted.py`, plus the two-run restart test in `test_resume.py`. Phase 1 ports them.
  - On every pull request they run in-process, against the testkit's fake gateway, which enforces the policy model.
  - From 2.2, the policy suite also runs on every pull request that changes a lifecycle file, the compiled configuration, the policy compiler or the pinned agentgateway version, and on every merge. It runs the compiled configuration in one agentgateway container and checks every role's allow and deny matrix, so the compiler's real output is tested before it merges.
  - On every merge to `main`, and nightly, they run through the full compose stack.
  - A phase may change how a scenario runs. It may not change what the scenario asserts unless a decision record says why.
- **No security control in the worker, even temporarily.** Phase 1 runs only scripted scenarios, which don't need the tool list filtered. Live model runs start in Phase 2, once the gateway enforces roles.
- **Record decisions.** Spike results and any departure from the architecture go in `docs/decisions/` as short records: context, decision, consequences.
- **GOVERNOR stays read-only.** It remains the working system until mr-governor runs live in Phase 2. No changes flow back to it.

## 3. Overview

| Phase | Milestone | Outcome | Size | Needs |
|-------|-----------|---------|------|-------|
| 0 | Foundations | Workspace, ports, registry, testkit; spikes answered | L | |
| 1 | Domain split and containers | DS and a minimal `example` domain run end to end in compose, on a core that knows nothing about data science | XL | 0 |
| 2 | Gateway enforcement | Role-bearing phase tokens, compiled CEL policy, 403 at the gateway, audit from gateway logs | M | 1 |
| 3 | LLM gateway | Model tiers, two wire protocols, nested traces | M | 1 (2 for 3.3) |
| 4 | Memory | memory-service, engine priming, agent recall, outbox, Mem0 | L | 2 |
| 5 | Decision models | DecisionClient, question catalog, calibration, transition check | M | 3 (4 for 5.6) |
| 6 | Guardrails | guard-service in shadow mode, then enforcing; pinned tool catalog | L | 3, 5 (4.1 for 6.2, 4 for 6.5; 6.6 needs only 2) |
| 7 | Pydantic AI | A second agent runtime behind the same port | M | 2, 3 |
| 8 | Second domain | `example` grows into a real domain with a third-party MCP server | M | 4, 6 |

```mermaid
flowchart LR
  P0["0 Foundations"] --> P1["1 Domain split<br/>and containers"]
  P1 --> P2["2 Gateway<br/>enforcement"]
  P1 --> P3["3 LLM gateway"]
  P2 -->|"3.3 only"| P3
  P2 --> P4["4 Memory"]
  P3 --> P5["5 Decision models"]
  P4 -.->|"memory triage (5.6)"| P5
  P3 --> P6["6 Guardrails"]
  P2 -->|"6.6 only"| P6
  P4 -->|"Presidio (6.2), G5 (6.5)"| P6
  P5 --> P6
  P2 --> P7["7 Pydantic AI"]
  P3 --> P7
  P4 --> P8["8 Second domain"]
  P6 --> P8
```

The critical path is 0, 1, 2, 3.3, 5, 6, 8. With two or more engineers:
- Most of Phase 3 can run alongside Phase 2. Only 3.3 needs Phase 2's tokens.
- Phase 4 can run alongside Phase 3.
- Phase 7 can run alongside Phases 5 and 6.
- Guardrail subphase 6.1 needs only Phase 3, and 6.2 needs Phase 3 plus the Presidio adapter from 4.1, so both can start before Phase 5 finishes.
- Subphase 6.6, the pinned tool catalog, needs only Phase 2, so it can start alongside Phases 3 to 5.

## 4. Where GOVERNOR's code goes

| GOVERNOR | mr-governor | Subphase |
|----------|-------------|----------|
| `governor_common/lifecycle.py` | Core lifecycle schema. `GoalConfig` moves to the DS pack's `domain_config` | 0.5, 1.3 |
| `governor_common/_types.py` | Core types. DS fields move to `domain_outcome` | 0.3, 1.3 |
| `governor_client/monitoring/*` | `Monitor` port and `NoopMonitor` in core; `monitor-phoenix` adapter. `InMemoryMonitor` moves to the testkit | 0.4, 0.6, 1.6 |
| `governor_client/engine.py` | State machine and backtrack cap (from `LoopGuard`) in core, hosted by `services/engine`. The DS actions inside `run()` and the DS helpers at the end of the file move to the DS engine policy | 1.3, 1.4 |
| `orchestration/governor.py` | The engine's phase dispatcher, which calls the worker over HTTPS. Its phase-span attributes become the span contract in 1.6 | 1.4, 1.6 |
| `orchestration/specialist.py` | The loop moves to `governor-runtime`. Generic gates move to `governor-core`. DS gates and context providers move to the DS pack | 1.3, 1.5 |
| `orchestration/anthropic_client.py`, `models.py` | `llm-anthropic` adapter; model catalog | 1.5, 3.2 |
| `governor_client/mcp_client.py` | `ToolSession` over streamable HTTP, including its job polling | 1.5 |
| `security/audit.py` | An engine event subscriber, fed by gateway access logs from Phase 2 | 1.4, 2.4 |
| `security/loop_guard.py` | The engine's backtrack cap. Its unused tool-call counter is replaced by the budget breaker | 1.4 |
| `governor_client/runner.py` | Split four ways: `mrg-cli`, the engine's run API, the DS report builder, and pre-run checks in the DS engine policy's `preflight`. Its dataset reads move into ds-tools' inspection tools | 1.2, 1.3, 1.4, 1.7 |
| `governor_common/checkpoint.py` | Engine checkpoints and their manifest rules, selected by the content fingerprint that ds-tools computes | 1.3, 1.4, 1.9 |
| `governor_common/readme.py` | DS context provider | 1.3 |
| `governor_server/server.py` | ds-tools server with native MCP tools. The `call_tool` dispatcher is dropped. Setup in `main()` becomes an engine-only tool that seeds the run's configuration | 1.2, 1.9 |
| `governor_server/tools/**`, `realmlp_worker.py`, `governor_common/csv_io.py` | ds-tools | 1.2 |
| `governor_server/state/*`, `jobs.py`, `security/sanitizer.py` | `governor-mcp-kit` | 1.1 |
| `domains/data_science/lifecycle.yaml` and prompts | DS domain pack. Roles replace `allowed_tools` | 1.3 |
| `evals/phoenix/` (code evaluators and judges) | The DS pack's Phoenix eval definitions | 1.6 |
| `tests/e2e/` (12 scenarios) | Parity suite | 1.8 |

## 5. Phases

### Phase 0: Foundations (M0)

**Goal:** a workspace where every port exists, each with a null or stub adapter and a contract suite, and where the unknowns that shape later phases have answers.

**0.1 Workspace and CI** (S)
- A `uv` workspace at the repository root on Python 3.14, with ruff, mypy (strict), pytest and pre-commit.
- Templates for a package (pyproject, src layout, tests) and for a service Dockerfile (slim base, non-root user, health check).
- import-linter contracts from section 9 of the architecture. The core imports nothing else in the workspace. Adapters and domains import only the core and the MCP kit.
- GitHub Actions for lint, type checks, unit tests, contract suites, import-linter and container builds.
- `spikes/` is excluded from the workspace and from every check above. Each spike is a standalone project (CLAUDE.md).

**0.2 Spikes** (M, time-boxed, run alongside 0.3 to 0.6). Each spike ends in a decision record.

| Spike | Question to answer | Feeds |
|-------|--------------------|-------|
| S1 agentgateway MCP | Pin a release, then confirm each of these: JWT authentication against a remote JWKS; CEL access to custom claims (`jwt.role`, `jwt.deny`) and to `mcp.tool.target` and `mcp.tool.name`; `tools/list` filtering, and whether a rule can allow listing a tool without allowing calls (for the `catalog` role); the tool-name prefix format when targets are multiplexed; how a per-run target is registered (an admin API or a naming convention), routed by the token's `run_id`, and required by a rule to match it; tool-call limits keyed by `jwt.sub`; access logs that carry JWT claims and can be streamed; what a denial looks like on the wire. | 0.5, 1.9, 2.1, 2.2, 2.3, 2.4, 6.6 |
| S2 agentgateway LLM and hooks | In the pinned release: is the `/v1/decisions` route there, with Jev translation? What contracts do the guardrail webhook and the MCP guardrail hook use, and can the MCP hook see `tools/list` responses? Does the LLM listener accept a JWT? Can it enforce token and cost limits keyed by `jwt.sub`, and take its cost configuration from a file the policy compiler writes? Does its access log carry each call's token usage? Is the trace context propagated? | 2.1, 2.4, 3.2, 3.3, 3.4, 5.1, 6.1, 6.6 |
| S3 Pydantic AI | Map every `PhaseHooks` point and `PhaseSpec` field to a real API: MCP over streamable HTTP with an auth header, tool-call interception, wrapping a tool call (for job polling), message injection, forced exit, usage limits, per-call usage, trace propagation through its HTTP clients, and whether it passes system prompt text through unchanged (G1 matches registered sections inside it). | 0.4, 7.1 |
| S4 Decision model access | Which endpoint we use for Jev (TypeSafe, OpenRouter or AIMLAPI); its latency on a guard-sized input; how it refuses; what it costs. | 5.1 |
| S5 RealMLP on Linux | Does GOVERNOR's macOS-only crash happen in a Linux container? Decide whether to keep the subprocess. Measure the cost of running each slow tool in a child process that can be killed, which job cancellation needs (1.1). | 1.1, 1.2 |

If S1 shows that CEL cannot express the role policy, stop and revisit section 7.1 of the architecture before Phase 2. This is the plan's largest single risk.

S1 and S2 ran on agentgateway v1.8.1. CEL expresses the role policy. Their decision records are `docs/decisions/0001-spike-s1-agentgateway-mcp.md` and `0002-spike-s2-agentgateway-llm.md`, and the changes they imply for later subphases are in the review queue under "Spikes S1 and S2".

**0.3 Core kernel** (M)
- A generic `Registry[T]` with entry-point groups and lazy loaders, generalized from GOVERNOR's `register_monitor`. An unknown adapter name is a startup error. When a known adapter fails to start, a fail-open port falls back to its null object and a fail-closed port stops the run.
- Typed configuration (pydantic-settings), plus a helper for building each service's composition root.
- An event bus (Observer) carrying the domain events in principle 6.
- Canonical types: messages, tool specs, tool results and cost. Message sections carry their source (instruction, README, tool result, memory), so prompt assembly can present untrusted content as data. Guards don't rely on these labels, because the worker writes them (architecture section 7.6).

**0.4 Ports and generic decorators** (M)
- Protocols, value types, and null or stub implementations for every port in section 6, including `ToolServerLauncher`, `RunStore` and `CallLog`.
- The `PhaseHooks` and `PhaseGate` interface. Check it against spike S3 before freezing it.
- The `EnginePolicy` interface (declared tools, `preflight`, `on_phase_start`, `on_phase_end` with trigger and directive overrides, `should_halt`, `finalize`), based on `ClientPolicy` in GOVERNOR's `designs/domain-split.md`. `on_phase_end` runs before the engine closes the phase span.
- Decorators that wrap any port: timeout, circuit breaker, budget breaker and monitoring.
- The engine-side tool facade, which raises a typed authorization error on a gateway denial (for agentgateway, JSON-RPC `-32602 "unknown resource"` or the run binding's HTTP 403, decision record 0001) and records the denial on the run. The engine checks for a recorded denial after each hook returns, so a missing grant fails the run whatever an `EnginePolicy` hook does with the error.

**0.5 Lifecycle and policy model** (M)
- The core lifecycle schema: phases, transitions, backtracking with a backtrack cap, roles (including expansion of goal tool lists), model tiers, budgets and deadlines, one order of preference for the trigger of a budget-exhausted exit, and an opaque `domain_config` block. `GoalConfig` is not ported into the core.
- The policy model:
  - Each role maps to a set of qualified tools (`target/tool`). A role can name a goal's tool list (`$goal.modeling_tools`) instead of copying it. The loader expands it into one plain role per goal, and the phase gets the role for the run's goal, so the compiler and the tokens see only plain roles.
  - Roles are agent roles, or engine roles marked `kind: engine`. An engine role is built from the core's control-plane tools and the tools the domain's `EnginePolicy` declares.
  - It also covers the `deny` overlay and the `catalog` role.
- Validation rejects:
  - unknown tools;
  - an agent role that no phase uses;
  - an engine role assigned to a phase;
  - an agent role that holds a tool the domain manifest marks `engine_only`.
- Built in `governor_core.lifecycle` and `governor_core.policy`. The domain validates `domain_config` with its own model and passes its goals' tool lists to `resolve_lifecycle`, which expands goal roles, builds engine roles and checks every role against the tool catalog (review queue, "Phase 0.5").

**0.6 Testkit** (M)
- A contract suite for each port, parameterized over adapters.
- A scripted LLM that returns canned completions in mr-governor's canonical format, a stub decision client, an in-memory event sink, and an in-memory monitor (GOVERNOR's `InMemoryMonitor`).
- A fake gateway: an in-process `ToolSession` that enforces the policy model. It serves MCP servers in-process through the MCP SDK's in-memory transport, so serialization, structured content and job handles are still exercised. Unit tests, contract tests and the per-PR parity run use it.
- Fakes for `RunStore` and `CallLog`.
- `make test-contract` checks that every project under `adapters/` and `domains/` runs a contract suite, and fails if no contract test runs. The testkit's choices (the job-handle convention, the fake gateway's simplifications) are in the review queue under "Phase 0.6".

**Exit:**
- Contract suites pass against the null and stub adapters. Each reference adapter joins its port's suite when it lands.
- CI is green, including import-linter.
- Decision records for spikes S1 to S5 are merged.
- The hook and engine-policy interfaces are frozen.

### Phase 1: Domain split and containers (M1)

**Goal:** data science runs end to end as separate containers over HTTPS, on a core that knows nothing about data science, and a minimal second domain proves it. This is the largest phase.

**Two refinements to the architecture:**
- agentgateway joins in Phase 1 as a pass-through proxy for both its listeners, with no authentication or authorization yet. The worker talks only to gateway URLs from the start and never holds a provider API key. Phase 1 runs one run at a time, so the gateway sends ds-tools calls to the only registered container. Phase 2 adds checks, plus routing by the token's `run_id`, which concurrent runs need.
- Phase 1 runs only scripted scenarios, so nothing in the worker needs to filter tools. Live model runs start in Phase 2.

**Order:**
- 1.2 needs 1.1.
- 1.3, 1.4, 1.5 and 1.6 can start at once. 1.4 uses the testkit's `RunStore` fake until 1.9 lands.
- 1.9 needs 1.1. Its seeding contract test needs 1.2.
- 1.7 needs 1.2 and 1.5. Its launcher wiring and `mrg-cli` also need 1.4 and 1.9.
- 1.8 needs 1.3, and its compose run needs 1.7. Harness work can start alongside 1.4.
- 1.10 needs 1.1 and 1.4.

**1.1 MCP kit** (M)
- Scaffolding for streamable-HTTP MCP servers: TLS, a health endpoint for the container's health check, and in-process serving for tests through the MCP SDK's in-memory transport.
- The state ledger (from `governor_server/state/`), the job manager for slow tools (from `jobs.py`), the input sanitizer (from `security/sanitizer.py`), schema helpers and a `RunStore` client for tool servers.
- The job manager marks its job-status tools for every server built on the kit. Jobs belong to the server's run. An engine-only tool cancels the run's unfinished jobs and returns once they have stopped. GOVERNOR's job timeout only marks a job failed, so the kit makes cancellation real: each job writes to the ledger through a handle that closes on cancel or timeout, and long fits and searches run in a spawned child process that the kit kills. Short tools stay in threads behind the closing handle. The child-process path generalizes GOVERNOR's `_run_realmlp_worker`, and the server never forks ([decision record 0005](../decisions/0005-spike-s5-realmlp-linux.md)). The kit also fences visits: the engine opens each visit on every tool server (`open_visit`) and closes it with `cancel_jobs`, and fenced tools are refused in between, so checkpoints see a still ledger ([decision record 0006](../decisions/0006-mcp-kit-visit-fence-and-jobs.md)).

**1.2 ds-tools server** (L)
- Every MCP tool in GOVERNOR's `server.py` becomes a native MCP tool: the 73 tools in `_TOOL_TABLE`, plus the job, ledger, config, dataset and checkpoint endpoints. The `call_tool` dispatcher and `list_phase_tools` are not ported.
- Port the tool modules, `schemas.py` and their unit tests. Tools in `_SLOW_TOOLS` become job tools.
- Tools whose results DS gates react to (shape changes, refusals such as `stack_models` on a resampled split) return MCP structured content, such as a shape or a refusal code, so gates read fields rather than message text.
- RealMLP and TabM fits run like other fits, in the kit's child process, with no RealMLP-specific worker or thread pinning (spike S5 found no crash on Linux).
- The container loads the dataset at start from its launch options (1.9), as `main()` does today, including the README and auxiliary datasets that `_preload_dir` finds.
- Engine-only tools, marked `engine_only` in the manifest:
  - inspection over the loaded dataset: header, target profile, content fingerprint (the ported `CSVFingerprinter`), schema hash (`compute_dataset_id`), the metrics ds-tools can compute (`is_supported_target_metric`), and optional capabilities such as the forecasting extra;
  - a seeding tool that writes the run's configuration (1.9);
- The engine therefore never reads the dataset itself, and the identity and metric code exists only in ds-tools.
- One container image, with one instance per run, started by the launcher (1.9).

**1.3 Data-science domain pack** (L)
- **`lifecycle.yaml` in the new schema.** Roles come from today's per-phase `allowed_tools`. Goal-dependent phases name the goal's tool list (`$goal.modeling_tools`) instead of copying it, so `GoalConfig` in `domain_config` stays the only copy of those lists, and the loader expands them into one role per goal. `report_metrics` moves into `domain_config` too. The lifecycle declares the order of preference for a budget-exhausted exit, from GOVERNOR's `_choose_stuck_exit_trigger`: `data_issue`, then `below_threshold`, then the first other non-success trigger, and `success` only for a phase such as EDA that declares nothing else.
- **Prompts**, from `governor_client/domains/data_science/prompts/`.
- **Context providers:** the README block and the data-size guidance. The README is presented as data with its source labelled, not as GOVERNOR's "authoritative guidance" (problem P5).
- **Phase gates:** the FE column cap and the scorecard (reflections and its stagnation hard gate, tighter past the peak), reading the structured results from 1.2. The past-peak forward redirect needs the visit history, which gates do not see, so it runs in `on_phase_end` when the scorecard gate ended the visit. GOVERNOR's tests that pin both ends of these messages become tests across the pack and ds-tools.
- **Engine policy:**
  - `preflight`, from `runner.py` and the start of `WorkflowEngine.run()`: target validation, goal inference, the metric-unsupported halt and the forecasting-dependency check. It calls ds-tools' inspection tools (1.2), then either halts the run or calls the seeding tool with the run's configuration.
  - `on_phase_end` adds the `resample` rule (GOVERNOR's `_augment_directive_for_l1_refusal` in `specialist.py`). The rule keys on `stack_models`' refusal (`reject_stack_if_resampled`, which refuses to stack on a resampled split), not on a refusal by `resample`, and adds `resample` to the forbidden tools of every visit that ends in a backtrack (`below_threshold`, `data_issue` or a forced backtrack), never to a `success` exit. It merges into the agent's own directive and reads the refusal codes from that visit's tool-call events (1.5). Its unit tests come from `test_directive_l1_augment.py`, and new tests drive each exit path (signal, silence, error loop, past peak, budget, deadline) through `on_phase_end`.
  - The between-phase actions now inline in `WorkflowEngine.run()`: the early-backtrack directive, the wide-dataset override, iteration keying and archive, the resample undo before Tuning, the last-chance blend on a backtrack-cap halt, and the final metric refresh.
  - The policy declares every tool it calls, inspection and seeding included, and the engine role is built from that list. The ported actions keep GOVERNOR's best-effort error handling. The engine's tool facade (0.4) records every 403 on the run, so a denial still fails the run when an action catches it.
- **Progress signal:** metric direction and the historic-best ledger key. This replaces the metric names hard-coded in `specialist.py`, `engine.py` and `runner.py`.
- **Outcome and report builder:** `best_config`, `target_metric_ever_computed`, plus the summary, narrative, leak detection and target detection now in `runner.py`.
- **Subject identities:** the content fingerprint, computed in ds-tools (1.2), is recorded with each checkpoint and selects one on resume. The schema hash (`compute_dataset_id` in GOVERNOR's `designs/cross-run-memory.md`), also from ds-tools, keys memory scope from Phase 4. As in that design, each item also records the dataset's content hash, and `--dataset-id` overrides the scope when a column is renamed or added.

**1.4 Engine service** (L)
- Port `WorkflowEngine` from `engine.py`: the state machine, backtracking, directives and the backtrack cap (GOVERNOR's `LoopGuard.record_backtrack`). Stagnation and plateau detection now use the domain's progress signal. The engine calls the domain's engine policy at each hook.
- The run start, in order: price the models, launch ds-tools, run `preflight` (which seeds the run's configuration), restore a checkpoint when resuming or restarting, then start the first phase. The restore skips only the `_config_*` keys that the start-up load, the seeding tool and the launch options set (1.9), so the new configuration wins. The domain pack's engine profile names that skip list. Everything else comes back with the restored ledger: the cleaned dataset and auxiliary tables, and state that tools keep under the same prefix (`_config_resampled`, `_config_augmented`, `_config_log_transformed_cols`).
- When a visit's deadline passes or its budget is spent with no `PhaseOutcome`, the engine cancels the worker's phase run and closes the visit with the budget-exhausted trigger. Whenever a visit ends, the engine cancels the run's unfinished jobs and waits for the cancel to return before `on_phase_end`, the checkpoint and the next visit (1.1).
- Checkpoints, resume and restart from a named phase, stored through the `RunStore` port, with GOVERNOR's `CheckpointManifest` rules: a checkpoint counts only if the engine committed it (1.9) and its fingerprint and goal match. A resume loads the latest committed checkpoint. A restart (GOVERNOR's `--restart-from`) loads the boundary before the named phase, as `CheckpointManager.split_at_phase` returns it, or nothing when restarting from the first phase, and demotes later phases to attempt history.
- A run API over HTTPS: submit, status, cancel and an event stream. A submit resumes automatically when a matching checkpoint exists, as GOVERNOR's `--resume` does by default, unless it asks not to or names a phase to restart from.
- The audit log and run records become event subscribers (from `security/audit.py`). They replace the specialist's 16 direct audit calls. In Phase 2, gateway access logs become the source for tool calls (2.4), and for model calls once 3.3 lands.

**1.5 Reference runtime and agent-worker** (L)
- Extract the tool-use loop from `specialist.py` into `governor-runtime`.
- Port the generic gates into `governor-core`: silence, consecutive errors and invalid triggers. The per-phase tool-call limit becomes the budget breaker over `PhaseSpec`'s budgets, so there is one counter, not two. When a budget runs out, the breaker ends the visit and reports the exhaustion. The engine then picks the trigger (1.4), and `on_phase_end` can add to the directive (1.3).
- The agent-worker service: `POST /phase-runs`, `DELETE /phase-runs/{id}` to cancel, server-sent events and a `PhaseOutcome` at the end. `PhaseSpec` carries the visit's deadline, so the worker can stop itself first. Tool-call events carry each result's structured refusal code, for `on_phase_end`.
- An `llm-anthropic` adapter (from `anthropic_client.py`), pointed at the gateway's LLM listener.
- A `ToolSession` over streamable HTTP to the gateway's MCP listener. Like GOVERNOR's `MCPClient`, it polls job handles from slow tools itself, so polling costs no model turns. Job-status calls don't count against the tool-call budget.

**1.6 Phoenix** (S)
- The `monitor-phoenix` adapter and its tests, ported from `monitoring/phoenix.py`.
- A span contract that keeps what GOVERNOR's evaluators read:
  - `governor.phase.*` on phase spans (set in `orchestration/governor.py`), including `transition_overridden` and `specialist_trigger`;
  - the run span's name, `governor.workflow`, and its attributes from `runner.py` (`governor.termination_reason`, `governor.backtracks`, `governor.target_score`, `governor.configured_target_metric`, `governor.best_model_stale_reason`, `governor.metric.*`), which the DS outcome builder maps from `domain_outcome`;
  - TOOL spans named by the bare tool name (`grid_search`, not `ds-tools/grid_search`), with the target as an attribute, so filters such as `name == 'grid_search'` still match.
- The tests in `test_monitoring.py` pin these, and they drive the engine's `on_phase_end` through to the span, not only the dispatcher.
- Port `evals/phoenix/` (code evaluators and judges) into the DS pack as its Phoenix eval definitions. Each evaluator's span filter becomes a contract test.
- An `infra/phoenix` project: container, persistent volume and configuration.

**1.7 Compose stack** (M)
- `infra/certs`: a local development CA and a certificate for each service.
- `infra/agentgateway`: a pass-through configuration that multiplexes the run's ds-tools, plus an LLM listener that holds the provider key.
- `infra/compose`: the full stack from one `docker compose up`, with health checks and start order. It also provides the engine's access to the Docker Engine API (for the launcher) and the `RunStore` volume.
- `apps/mrg-cli`: submit a run (with `--no-resume` or `--restart-from`), follow its events and fetch its results. This replaces the `governor` command in `runner.py`.

**1.8 Parity suite** (M)
- Port the e2e harness as a `ScriptedRuntime`, an `AgentRuntime` that replays canned tool calls through a `ToolSession`.
- On every pull request, the scenarios run in-process: engine, `ScriptedRuntime` and ds-tools served in-process by the MCP kit, behind the testkit's fake gateway.
- On every merge to `main`, and nightly, they run through the compose stack, with the real gateway and a launched ds-tools container per scenario.
- Add scenarios that GOVERNOR's set lacks:
  - a group column, so the configuration the engine seeds is tested;
  - a visit that exhausts its budget after a resample refusal, which must exit with the preferred non-success trigger and a directive that forbids `resample`;
  - the resample undo before Tuning, and the last-chance blend on a backtrack-cap halt.

**1.9 Run launcher and run store** (M)
- A `launcher-docker` adapter for `ToolServerLauncher`. It does four things:
  1. Starts the run's ds-tools container from the image that the compose build produced (from 6.6, only the digest that the catalog approved), with its launch options: the dataset location (a file, or a directory with `--train-file` and `--ignore-files`), the job timeout, and the run's `RunStore` mounts.
  2. Waits for the container's health check, through the Docker Engine API. The image sets a short health start interval.
  3. Registers the container with the gateway under the run's id, as spike S1 decided.
  4. Removes the container when the run ends.
- The seeding tool (1.2) sets the `_config_*` ledger keys that GOVERNOR's `server.py` `main()` sets from its command line:
  - target and group columns, goal, metric and whether it is supported, and target score;
  - report metrics.

  README and auxiliary datasets come from the start-up load (1.2), as in `_preload_dir`, and the results location from the launch options, as GOVERNOR's `--results-dir` does. A contract test compares the launch options and the keys that the load and the seeding tool set with what GOVERNOR's `main()` sets, and the resume restore (1.4) skips exactly the `_config_*` keys in this list, so leak guards, group-aware cross-validation, the metric-unsupported halt and the README block keep working.
- A `runstore-fs` adapter on a shared volume, with three trees, each split by run:
  - `runs/<run>/` holds the run records: audit log, phase records, attempt history, summary and narrative. Only the engine writes them.
  - `results/<run>/` holds artifacts: out-of-fold predictions, holdout ids and deliverables such as `submission.csv`.
  - `checkpoints/<run>/` holds the run's checkpoints, written by ds-tools.
- The engine commits each checkpoint after `save_checkpoint` returns, by recording its phase boundary, fingerprint, goal and hash in an engine-only index under `runs/`. Resume considers only committed checkpoints, so a crash between the two writes never restores an unrecorded phase, and ds-tools checks the hash before unpickling. Once a newer run commits a phase for the same fingerprint and goal, the engine prunes a finished older run's checkpoint for that phase, so disk use stays near GOVERNOR's. Within a run, each visit's checkpoint gets a new name, and after each commit the engine deletes the run's checkpoints that its index no longer references ([decision record 0007](../decisions/0007-run-store-layout-and-launcher.md)).
- ds-tools mounts its own run's `results/` and `checkpoints/` directories read-write, earlier runs' read-only, and never `runs/`, so concurrent runs never write each other's files. Cross-run stacking keeps its `results/*/oofs/` scan, which excludes the current run. Tools write files through the kit's `RunStore` client by name, never by path, so an agent-chosen `output_path` such as `generate_submission`'s cannot leave the run's directory.
- This departs from GOVERNOR's layout, which keeps run records in `results/<run>/` and shares `checkpoints/<fingerprint>/` across runs. The ported `test_resume.py` and restart scenarios assert the new layout, with a decision record (section 2).

**1.10 Minimal example domain** (S)
- A two-phase `example` pack:
  - a small MCP server of its own, built on the MCP kit;
  - roles, prompts, one gate, a progress signal and an engine policy.
- It is the reference `DomainPack` for the contract suite.
- Later phases implement each new domain extension point for `example` as well as for data science: the memory policy (4.2), domain questions (5.3), the output guard (6.5) and risky-tool marking (6.7).

**Exit:**
- The ported and new scripted scenarios pass in-process and through compose.
- An `example` run passes in compose.
- `grep -ri "data.science" packages/` finds nothing.
- The worker's environment holds no provider key and no third-party credential.

### Phase 2: Gateway enforcement (M2)

**Goal:** agentgateway enforces tool access by role, and nothing else does.

**2.1 Identity** (M; built as decision record 0011 describes)
- An `identity-local` adapter: the signing key on an engine volume, JWKS over HTTPS, and key rotation with overlapping keys.
- One token per phase visit, with the claims in section 7.1 (`role`, `deny`, `mem_scope`, `run_id` and audiences) and a lifetime measured in minutes.
- A refresh endpoint that renews tokens only for the active phase visit, only before the visit's deadline, and only within its budget. The budget check reads the running tally per `sub` that the `CallLog` (2.4) keeps, so a refresh makes no extra call to the gateway, and job-status calls are not counted. Tool-call counts are there from Phase 2. Token and cost usage join once 3.3 makes the LLM listener verify the token, and until then the deadline and the worker's breaker bound model spend.
- An engine token per run, with the run's `run_id` and `mem_scope`, for control-plane tools, memory recall and memory writes.
- A catalog token with the `catalog` role, which lives for seconds, is held only by the engine and is used only to list tools (6.6).

**2.2 Policy compiler** (M)
- A `gateway-agentgateway` adapter that compiles roles into CEL rules, in the schema that spike S1 confirmed. It covers:
  - the `deny` overlay;
  - the binding of per-run targets to the token's `run_id`;
  - tool-call limits per `sub`, emitted from the lifecycle budgets where spike S1 showed the gateway supports them;
  - the engine role and the `catalog` role.
- `mrg policy compile` writes the gateway configuration and runs offline. CI fails if the checked-in configuration is out of date with the lifecycle files.
- The policy suite (section 2): the compiled configuration in one agentgateway container, in front of stub MCP targets registered for two runs, checked against every role's allow and deny matrix and against the run binding.

**2.3 Gateway configuration** (S)
- JWT authentication on the MCP listener against the engine's JWKS.
- The compiled authorization rules and `tools/list` filtering.
- Routing to the run's ds-tools container by the token's `run_id`.
- Access logging that records each token's `sub` and `jti`, streamed to the engine.
- Built (record 0018): routing is one endpoint per run (record 0001), bound by the compiled static rule and proven by the launcher's two-token probe; the stream is OTLP/HTTP into the engine's `POST /v1/logs`, which already feeds the in-memory call log, so 2.4's `CallLog` adapter builds on that receiver.

**2.4 Worker and engine changes** (S)
- The worker sends the phase token as a bearer token and turns a gateway denial into an error tool result.
- The engine's control-plane calls go through the gateway with the engine token. At preflight the engine lists its tools with that token and fails the run if a declared tool is missing.
- A `CallLog` adapter in `gateway-agentgateway` reads the streamed access log and keeps a running tally per `sub` for the refresh check (2.1).
- The audit subscriber records the access log as the system of record for tool calls. It counts job-status calls without reconciling them, and flags any other call the worker's events omit or invent. Model calls join once 3.3 makes the LLM listener verify the token.
- Built (record 0019): a denial is a JSON-RPC `unknown resource`, a 403 or the gateway's over-limit result (HTTP 200, `x-ratelimit-remaining: 0`), all raised as `ToolAuthorizationError`; preflight lists with the engine token and with a catalog token; `AccessLogCallLog` deduplicates retried exports and keeps its records in a file on the engine's volume; the audit log carries the gateway's records and a reconciliation, which the parity suite and the compose tests check is clean.

**2.5 Network isolation** (S)
- Set up the compose networks:
  - Only agentgateway can reach ds-tools (and memory-service later).
  - The worker can reach only the engine, the gateway and Phoenix's OTLP endpoint.

**2.6 Security test suite and live runs** (M)
- Negative tests against the real gateway. Each of these must fail:
  - a call outside the role;
  - a call to a tool that `tools/list` didn't advertise;
  - a call with an expired token, the wrong audience or a bad signature;
  - a call with a token from a finished phase visit;
  - a refresh after the visit's deadline, or after its tool-call budget is spent;
  - a call to a tool on the token's `deny` list;
  - an agent token calling an engine-only tool;
  - a token from one run calling another run's ds-tools;
  - a direct connection to ds-tools.
- The testkit's fake gateway runs the cases it models (roles, `deny`, engine-only tools), which shows that it agrees with the real gateway on them. Token checks, run binding and network isolation are covered only by the policy suite and the real gateway.
- A live smoke test (one run on a real model) runs on demand and nightly from here on.
- Built (record 0020): token checks, the agreement and the refresh cases in the policy suite (the engine's run API in process, fed by the gateway's real access-log export); the deployed-stack cases in `apps/mrg-cli/tests/compose/test_security.py`; `make live-smoke` with `infra/compose/live.override.yaml`. Measured: agentgateway v1.8.1 takes a token for 60 s past its `exp`.

**Exit:**
- An out-of-role tool call returns 403 at the gateway, and the worker contains no authorization code.
- No network route reaches ds-tools except through the gateway.
- The audit log's tool calls come from the gateway.
- The parity suite still passes.

### Phase 3: LLM gateway (M3)

**Goal:** models switch through configuration, and every model call shows up in Phoenix under its phase.

**3.1 Bridge** (M; built as decision record 0018 describes)
- `ModelClient` × `WireProtocol` (`AnthropicMessages`, `OpenAIChat`) × `Endpoint`.
- An `llm-openai` adapter. Run the contract suite against both protocols.

**3.2 Model tiers and catalog** (S)
- Tiers (`fast`, `standard`, `reasoning`) in the lifecycle, bound to model ids in run configuration.
- `models.py` becomes a catalog of pricing and capabilities. Cache markers and thinking settings go only to models that support them. Engine preflight rejects a model it cannot price, as GOVERNOR's runner does. The catalog is the only price list: from 3.3, the policy compiler writes the gateway's cost configuration from it.

**3.3 LLM listener** (M, needs Phase 2)
- Provider routes and failover in agentgateway.
- The listener requires the phase token, limits which tiers each role may use, and applies the token and cost limits per `sub` that the policy compiler emits from the lifecycle budgets, where spike S2 showed the gateway supports them.
- Token usage and cost per `sub` join the `CallLog` (2.4), so the refresh check covers model spend and the audit covers model calls. Cost is attributed to the run and the role.

**3.4 Trace propagation** (S)
- The Phoenix adapter configures OpenTelemetry's W3C propagator and HTTP client and server instrumentation (httpx, ASGI) against its own tracer provider, so every HTTP hop carries trace context.
- Add `Monitor.inject(carrier)` for context carried in a payload, such as the phase span context in `PhaseSpec`.
- Check in Phoenix that worker and gateway spans nest under the phase spans.

**3.5 Worker resilience** (S)
- Request timeout, circuit breaker and budget breaker decorators on `ModelClient`. The worker's budget lets it end a phase cleanly, and report the exhaustion, before the engine's limits stop it. Retries and failover stay at the gateway.

**3.6 Mock provider** (S)
- A `mock-llm` container in the testkit that serves scripted completions on both wire protocols. The reference runtime (and Pydantic AI later) can then run the parity scenarios through the real LLM gateway without spending tokens.

**Exit:**
- The same run on two providers differs only in configuration.
- Worker and gateway spans nest under phase spans in Phoenix.

### Phase 4: Memory (M4)

**Goal:** runs learn from earlier runs, through engine priming and agent recall.

**4.1 memory-service** (M)
- An MCP server with the `recall_memory` and `remember` tools and a filesystem (JSONL) `MemoryStore`.
- It validates the forwarded token itself and takes the scope from the token's `mem_scope` claim.
- It writes to its store synchronously and returns an error when the store is down, so the engine's outbox is the only retry loop.
- It redacts personal data on every write before storing, with the `guard-presidio` adapter, which lands here. The redaction stays in memory-service as G5's first step, and 6.5 adds the classifier after it.
- It sits behind the gateway with the same network isolation as ds-tools.

**4.2 Domain memory policy** (M)
- The DS `MemoryPolicy` decides:
  - which facts to distill after each phase and each run;
  - the memory scope, which is the schema hash from 1.3, with the content hash recorded on each item and `--dataset-id` as an override;
  - how recalled items render in a prompt.
- It builds on GOVERNOR's `designs/cross-run-memory.md`.
- A minimal memory policy for `example`.

**4.3 Engine priming and the outbox** (M)
- At phase start, the engine recalls memories under its engine role and adds them to the prompt as a labelled, untrusted section. Items whose content hash matches the current dataset rank first, and the rest are labelled as coming from a dataset with the same schema.
- Distilled facts go through a SQLite outbox on a volume, with idempotency keys (`run_id/phase/seq`). Only the engine writes memories.

**4.4 Agent recall** (S)
- Add `memory/recall_memory` to the DS roles that should have it, and add prompt guidance on when to call it. Then recompile the policy.
- memory-service joins each run's endpoint as a shared target, with the gateway set to fail open on a target that is down, so a memory outage fails only the memory call (decision record 0029).

**4.5 Mem0** (M)
- A `memory-mem0` adapter that passes the `MemoryStore` contract suite, and an `infra/mem0` project.
- A `CompositeMemoryStore` writes to both the filesystem and Mem0 during the migration. Existing filesystem items are copied over once.

**4.6 Backfill** (S, optional)
- An `mrg memory import` command, run by the engine, so mr-governor starts with history. It reads GOVERNOR `results/` directories, and for each dataset gets the scope from the DS `MemoryPolicy` (4.2), using ds-tools' inspection tools on a launched instance. It then sends the distilled facts through the engine's outbox under an engine token for that scope, so every item passes redaction and triage like any other write.
- Built (record 0029): the scope comes from the domain's preflight on the launched instance, so imported facts land where a new run on that data recalls; each source's facts are filed under `governor-<run>` with keys `<run_id>/import/<n>`, so an import repeated stores nothing new.

**4.7 Zep/Graphiti** (M, can come after Phase 8)
- A `memory-zep` adapter and an `infra/zep` project, to prove that the port fits a graph store.

**Exit:**
- A second run on the same dataset recalls the first run's facts, both through priming and through an agent call.
- The run still succeeds with Mem0 stopped.

### Phase 5: Decision models (M5)

**Goal:** decision models are a configured capability with calibrated thresholds.

**5.1 Decisions API adapter** (M)
- A `decisions-api` adapter that calls the LLM gateway's `/v1/decisions` route, with tight timeouts and a circuit breaker.
- `Refused` covers a refusal answer inside a 200. agentgateway's 502 on an untranslatable answer (`text/plain`, `failed to process LLM response`) is a failure, as are upstream errors, which pass through with their own status; the full mapping is in [decision 0004](../decisions/0004-spike-s4-decision-model.md). Guard-path timeout: 1 s (measured p99 about 250 ms).

**5.2 LLM judge and fallback chain** (S)
- A `decisions-llm-judge` adapter that uses structured output on any chat model.
- A fallback decorator that tries the decision model, then the LLM judge, then the use's fail mode.

**5.3 Question catalog** (S)
- Questions are versioned data: name, type, instructions, choices or levels, and version.
- Core questions live in `governor-core`, and domain questions in each domain pack. The DS questions start from GOVERNOR's judge prompts (`transition-justified`, `directive-applied`). Questions are reviewed like prompts.

**5.4 Policies and calibration** (M)
- A `DecisionPolicy` for each use: thresholds, the uncertain band, the action on refusal, and escalation.
- Calibration records, one per (question version, model) pair.
- `mrg decisions calibrate` builds a Phoenix dataset from traces and fits the thresholds.
- Startup fails if a use that can block has no calibration record. Advisory and shadow uses may run on a provisional record, and their `DECISION` spans become the calibration data.

**5.5 Transition check** (S)
- Advisory only: after every phase visit, whatever its trigger, the engine asks whether the phase met its exit criteria and, after a backtrack, whether the directive was applied. It flags the phase span and blocks nothing.

**5.6 Memory triage** (S, needs Phase 4)
- For each write, memory-service asks whether the item is durable and specific, then stores or drops it. Triage runs after redaction (4.1) and, from 6.5, after G5's classifier.

**5.7 Second binding** (S)
- Bind a second vendor's decision model, to prove that switching takes only configuration and a calibration record.
- Model routing (a choice over tiers) waits until the transition check has gathered calibration data.

**Exit:**
- Every phase span carries a transition-check decision.
- A second decision model binds with only configuration and a calibration record.

### Phase 6: Guardrails (M6)

**Goal:** every guard point in section 7.6 is enforced outside the worker. Each guard starts in shadow mode.

**6.1 guard-service** (M)
- Hosts the `GuardChain`.
- Implements agentgateway's guardrail webhook (request and response) and the MCP guardrail hook, using the contracts that spike S2 confirmed.
- Caches each guard's verdict under the guard point, that guard's version and calibration record, and the content hash. Each item is therefore screened once per guard point however many turns repeat it. Recalibrating a guard retires only its own verdicts, and mode applies when a verdict is acted on, so promotion re-screens nothing.
- Takes provenance from the engine. For each visit, the engine registers the text of each instruction section it writes from trusted inputs (prompts, goal and metric lines, data-size guidance, a directive's trigger and tool lists). The guard service removes registered sections from the system text wherever they appear and screens everything else as untrusted, in system and user turns: README text, primed memory, tool results, model- or tool-written text such as a directive's rationale or attempt history, and gate messages. Assistant turns are left to G3. Labels from the worker are hints only.
- Gives each request a total latency budget as well as one per guard.
- Fails closed.

**6.2 Deterministic guards and Presidio** (M)
- Regex rules, allowlists and size limits.
- `guard-presidio` (from 4.1) for PII at G2 and G6. G5's redaction stays in memory-service (4.1).

**6.3 Classifier and judge** (M)
- A decision-model guard for injection and secret disclosure (G1, G3), using questions and calibration from Phase 5. It receives each new item, not the whole transcript.
- An LLM judge for the uncertain band.
- `guard-promptguard` as the fully local alternative.

**6.4 Shadow mode, then enforcement** (M)
- Verdicts are recorded as span events in Phoenix.
- A red-team set (seeded README injections, poisoned tool results, secret leaks, personal data in memory writes) plus real runs measure the false-positive rate.
- Then G1 and G2 switch to enforcement, and G5's classifier does too once 6.5 lands. G5's redaction has enforced since 4.1.
- LLM calls behind content-modifying response guards stay non-streaming.
- Built (record 0028): the gateway calls guard-service for every model call and tool call, and every `tools/list` the worker is shown, failing closed; every verdict is a span event on a `GUARDRAIL` span. On the shadow measurement G1's and G2's deterministic links enforce. Presidio at G2 and all of G3 stay in shadow mode (Presidio flagged about 10% of G2 items on synthetic data and 18% on a live Titanic run), and so does the classifier, whose records are provisional. guard-service asks Jev through a decisions listener on the guard network, with a token the engine mints.

**6.5 Memory and output guards** (S, needs Phase 4)
- G5's classifier runs in guard-service. memory-service calls it on every write, after its own Presidio redaction from 4.1.
- G6 runs as each domain's output guard in the engine, before reports and artifacts are written.
- Built (record 0028): guard-service's `POST /v1/screen` for `g5` and `g6`, the `guard-remote` adapter both callers select, `DomainPack.output_guard()` for both in-tree domains, withheld originals kept under `records/withheld/`, and the stack's G5 and G6 chains in shadow mode. The decision-model link at G5 waits for 3.3's route to the LLM listener.

**6.6 Pinned tool catalog (G7)** (M, needs only Phase 2)
- `mrg catalog approve` lists each per-run image offline, by running the image with a list-tools entrypoint that the MCP kit gains here, and records the image's digest. It asks the engine to list every other target through the gateway with the catalog token (2.1). It writes the snapshot of tool names, descriptions and schemas with hashes and digests, and it is the only writer.
- `mrg policy compile` stays offline. It fails if a role names a tool that is not in the catalog.
- The launcher starts per-run targets only from the digest that the catalog approved, and the manifest names only their image repository. Compose and CI approve the image they have just built. Engine preflight compares every other target's tools with the snapshot, memory-service included. At the start of each phase visit the engine compares the third-party targets again.
- If spike S2 showed that the MCP guardrail hook sees `tools/list` responses, guard-service compares every response instead.
- Built (record 0022): the catalog pins each tool's description and schemas with hashes; `mrg catalog approve --image` is the image-only approval compose runs on its builds and `--live` lists the shared endpoint through the engine; the engine reads the catalog at every run's start, launches only approved digests, fails preflight on any drift in any target and rechecks third-party targets at every visit. From 6.4, guard-service also compares every listing the worker is shown, at the gateway (record 0028).

**6.7 Risky tool calls (G4)** (S)
- Each domain pack marks its risky tools. The MCP guardrail hook sends calls to them to the guard service for a decision-model check.
- Built (2026-12-28, decision record 0025): the mark is in each pack's tool catalog, and the policy compiler writes it into the hook's metadata (`mcp-guardrails.yaml`), with the qualified tool name G4 screens.

**6.8 Bedrock Guardrails** (S, optional)
- For teams that want a managed service, add Bedrock Guardrails as an extra link. It can be the `guard-bedrock` adapter or the gateway's native integration.

**Exit:**
- Verdicts show in Phoenix.
- A seeded injection in a README is blocked.
- Personal data in a memory write is redacted.
- A changed tool description fails preflight, and so does a third-party one changed after preflight.

### Phase 7: Pydantic AI runtime (M7)

**Goal:** a third-party harness runs phases behind the same port, or we know exactly why it cannot.

**7.1 Adapter** (M)
- A `runtime-pydantic-ai` adapter, built on the API mapping that spike S3 recorded:
  - an MCP toolset over streamable HTTP, carrying the phase token, wrapped so that it polls job handles the way `ToolSession` does (7.1 serves the visit's `ToolSession` itself as the toolset, record 0016);
  - a model provider pointed at the LLM gateway;
  - `signal_transition` as the structured output;
  - usage limits for budgets;
  - capability hooks for gates (model-request and tool-execute hooks), with `RunContext.enqueue` for injecting messages mid-loop and `RunContext.cancel` for forced exits;
  - trace propagation through its HTTP clients (3.4).
  - Decision record 0003 lists what the adapter must also handle: structured content shown to the model instead of text, Pydantic AI's own retry budgets and model-facing text, and its daily version check.

**7.2 Capability declaration** (S)
- The adapter declares which hooks it honours. At startup, the engine refuses a domain whose gates the runtime cannot honour.

**7.3 Contract and parity runs** (S)
- Run the runtime contract suite, and run the parity scenarios through `mock-llm`. Check that its spans nest in Phoenix.

**7.4 Comparison** (S)
- Run a few live scenarios on both runtimes. Compare cost, turns, outcome and trace quality, and write up the result as a decision record.

**Exit:**
- The adapter passes the runtime contract suite, or a decision record lists the hooks it cannot honour.

### Phase 8: Second domain (M8)

**Goal:** grow `example` into a real second domain and prove that the core is domain-free.

**8.1 Domain spec** (S)
- Choose and specify the domain (the architecture suggests document research): phases, roles, tools and a fitness measure.
- Specified in [research-domain.md](research-domain.md) (document research, with the MCP `fetch` server as the third-party target, decision record 0018).

**8.2 Tool servers** (M)
- Grow the `example` MCP server into the domain's own server.
- Add one third-party MCP server behind the gateway. The gateway brokers its credentials, and its tools join the pinned catalog.
- Built as the `library` server in the example image, the MCP `fetch` server behind a Caddy proxy that checks the key the gateway's `backendAuth` sends, `corpus-web`, and shared targets in the Docker launcher (decision record 0019).

**8.3 Domain pack** (M)
- Lifecycle, roles, prompts, gates, engine policy, progress signal, memory policy, output guard and Phoenix evals.
- Built in `domains/example` (lifecycle, roles, prompts, gates, engine policy, progress signal, outcome telemetry and Phoenix evals); the memory policy, the output guard and the domain question wait for 4.2, 6.5 and 5.3 (review queue, Phase 8.3); 6.7 marks `fetch/fetch` risky.

**8.4 Leak review** (S)
- Any change this domain needs in `governor-core` counts as a leak. For each one: fix it properly in the core, record it, and add a test that would have caught it.
- Two leaks found and fixed (the engine's default tier binding, and the shared targets a launch names), with a test that scans shared code for any domain's vocabulary (decision record 0026).

**Exit:**
- The second domain runs end to end in compose, and `governor-core` gained no domain-specific code.
- Every core change it needed is recorded as a leak, with a regression test.

## 6. Testing strategy

| Layer | What it proves | When it runs |
|-------|----------------|--------------|
| Unit | Logic inside one package | Every pull request |
| Contract | Every adapter honours its port | Every pull request |
| Component | One service in its container, with fakes for its neighbours | Every pull request |
| Parity | GOVERNOR's 12 scripted scenarios, plus the ones 1.8 adds | In-process against the fake gateway on every pull request (from Phase 1); through the compose stack on merge to `main` and nightly |
| Policy | The compiled gateway configuration allows and denies exactly what each role's policy says | In one agentgateway container, on pull requests that change policy inputs and on every merge (from 2.2) |
| Security | Negative authorization tests (from Phase 2) and the red-team guard set (from Phase 6) | Against the fake gateway and stub or local classifiers on every pull request; against the real gateway and decision model on merge and nightly |
| Live smoke | One run on a real model for each domain | On demand and nightly, from Phase 2 |

## 7. Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| agentgateway's CEL cannot express the role policy, or its config schema changes between releases | Phase 2 needs a redesign | Spike S1 before Phase 2, and a pinned version. The policy compiler is the only code that knows the schema |
| The gateway cannot enforce limits per token `sub`, or cannot let a role list tools without calling them | Budgets bind only at refresh, or the `catalog` role can also call | Spikes S1 and S2. A worker can then overspend by at most one token lifetime, and only the engine ever holds the catalog token, for seconds |
| The access log does not carry token usage | The refresh check cannot see model spend | Spike S2. The deadline and the worker's breaker bound model spend until a `CallLog` adapter reads usage from the gateway's OTLP spans instead |
| The launcher needs the container runtime | A compromised engine controls the host's containers | The engine is already the trusted control plane, and only the launcher adapter uses the Docker API. A Kubernetes adapter with a narrowly scoped service account replaces it later |
| Decisions API support exists only in nightly builds | Phase 5 blocks on the gateway | Use a nightly build in development only. Where a release build is needed, use the LLM-judge adapter, which works through any gateway |
| Phase 1 takes longer than estimated | Everything after it slips | Land subphases independently. Start the parity harness early, so progress can be measured |
| Pydantic AI cannot honour a gate | Phase 7 delivers only part of its goal | The capability declaration and the startup check catch it. The reference runtime stays the default |
| The gateway cannot route by `run_id`, or cannot require a target's run to match it | Ledger state is lost mid-run, or a run reaches another run's ledger | Spike S1 tests both, and 2.6 has a cross-run negative test. One container per run limits the damage |
| Calibration needs data that exists only after real runs | Thresholds are guesses | Advisory and shadow uses run on provisional records and collect data before anything blocks |
| Guard false positives block real work | Runs fail | Shadow mode first, and a false-positive target for each guard before enforcement |
| Model spend during development | Cost | `ScriptedRuntime`, `mock-llm` and stub classifiers in pull-request CI; real models only on merge, nightly and on demand |

## 8. Defaults taken from the architecture's open questions

This plan adopts the recommendations in section 11 of the architecture:
- Jev is the first decision-model binding.
- The transition check stays advisory until it is calibrated.
- Mem0 comes before Zep.
- Each run gets its own ds-tools container.
- Each phase gets one role by default.
- No argument-level rules for now.
- The guard chain is local by default, with Bedrock Guardrails optional.
- Python 3.14 with `uv`.

A stdio-only third-party server is allowed only inside its own container that exposes HTTP. Phase 8 is the first phase that might need one. RealMLP needs no subprocess of its own (spike S5).

The plan adds two things the architecture doesn't specify:
- agentgateway joins in Phase 1 as a pass-through proxy.
- Live model runs start in Phase 2, so the worker never needs a temporary tool filter.

Both appear in the Phase 1 section above.
