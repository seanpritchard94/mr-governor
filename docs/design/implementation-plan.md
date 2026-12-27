# mr-governor: Implementation Plan

**Status:** Draft · **Implements:** the [reference architecture](reference-architecture.md) (approved 2026-12-27) · **Date:** 2026-12-27

## 1. How to read this plan

The work is split into nine phases. Each is numbered to match a milestone in section 10 of the architecture (Phase 0 is M0, Phase 1 is M1, and so on). Each phase is split into subphases.

- **A subphase** lands as one pull request, or a short series of them, and leaves `main` green.
- **A phase** ends with the exit criteria from the architecture and a demo in the compose stack.

Sizes are rough estimates for one engineer: **S** is a few days, **M** one to two weeks, **L** several weeks, **XL** a month or more. Re-estimate once the Phase 0 spikes have answered the unknowns.

## 2. Ground rules for every subphase

- **Definition of done.** A subphase is done when:
  - its tests pass, including the port's contract suite for any adapter;
  - mypy (strict) and ruff are clean, and import-linter passes;
  - each container it touches builds and passes its health check;
  - the docs are updated.
- **Port with tests, file by file.** Code moves from GOVERNOR along with its tests. If domain logic turns up in a generic module, it moves to the domain pack in the same pull request, not later.
- **The parity suite is the regression oracle.** GOVERNOR's 13 scripted end-to-end scenarios (`tests/e2e/scenarios/`) are ported in Phase 1 and run on every pull request after that. A phase may change how a scenario runs. It may not change what the scenario asserts unless a decision record says why.
- **No security control in the worker.** Phase 1 needs one temporary shim in the worker. It is marked `TEMPORARY(phase-2)`, and Phase 2 deletes it, with a test that fails while the marker remains.
- **Record decisions.** Spike results and any departure from the architecture go in `docs/decisions/` as short records: context, decision, consequences.
- **GOVERNOR stays read-only.** It remains the working system until Phase 1 reaches parity. No changes flow back to it.

## 3. Overview

| Phase | Milestone | Outcome | Size | Needs |
|-------|-----------|---------|------|-------|
| 0 | Foundations | Workspace, ports, registry, testkit; spikes answered | L | |
| 1 | Domain split and containers | DS runs end to end in compose on a core that knows nothing about data science | XL | 0 |
| 2 | Gateway enforcement | Role-bearing phase tokens, compiled CEL policy, 403 at the gateway | M | 1 |
| 3 | LLM gateway | Model tiers, two wire protocols, nested traces | M | 2 |
| 4 | Memory | memory-service, engine priming, agent recall, outbox, Mem0 | L | 2 |
| 5 | Decision models | DecisionClient, question catalog, calibration, transition check | M | 3 (4 for memory triage) |
| 6 | Guardrails | guard-service in shadow mode, then enforcing; pinned tool catalog | L | 3, 5 |
| 7 | Pydantic AI | A second agent runtime behind the same port | M | 3 |
| 8 | Second domain | A new domain with a third-party MCP server and no core change | M | 4, 6 |

```mermaid
flowchart LR
  P0["0 Foundations"] --> P1["1 Domain split<br/>and containers"]
  P1 --> P2["2 Gateway<br/>enforcement"]
  P2 --> P3["3 LLM gateway"]
  P2 --> P4["4 Memory"]
  P3 --> P5["5 Decision models"]
  P4 -.->|"memory triage (5.6)"| P5
  P3 --> P6["6 Guardrails"]
  P5 --> P6
  P3 --> P7["7 Pydantic AI"]
  P4 --> P8["8 Second domain"]
  P6 --> P8
```

The critical path is 0, 1, 2, 3, 5, 6, 8. With two or more engineers:
- Phase 4 can run alongside Phase 3.
- Phase 7 can run alongside Phases 5 and 6.
- Guardrail subphases 6.1 and 6.2 need only Phase 3, so they can start before Phase 5 finishes.

## 4. Where GOVERNOR's code goes

| GOVERNOR | mr-governor | Subphase |
|----------|-------------|----------|
| `governor_common/lifecycle.py` | Core lifecycle schema. `GoalConfig` moves to the DS pack's `domain_config` | 0.5, 1.3 |
| `governor_common/_types.py` | Core types. DS fields move to `domain_outcome` | 0.3, 1.3 |
| `governor_client/monitoring/*` | `Monitor` port and `NoopMonitor` in core; `monitor-phoenix` adapter | 0.4, 1.6 |
| `governor_client/engine.py` | State machine in core, hosted by `services/engine`. The DS helpers at the end of the file move to the DS pack | 1.3, 1.4 |
| `orchestration/governor.py` | The engine's phase dispatcher, which calls the worker over HTTPS | 1.4 |
| `orchestration/specialist.py` | Loop and generic gates move to `governor-runtime`. DS gates and context providers move to the DS pack | 1.3, 1.5 |
| `orchestration/anthropic_client.py`, `models.py` | `llm-anthropic` adapter; model catalog | 1.5, 3.2 |
| `governor_client/mcp_client.py` | `ToolSession` over streamable HTTP | 1.5 |
| `security/audit.py`, `security/loop_guard.py` | Audit becomes an event subscriber in the engine; the loop guard becomes a core generic gate | 1.4, 1.5 |
| `governor_client/runner.py` | Split three ways: `mrg-cli`, the engine's run API, and the DS report builder | 1.3, 1.4, 1.7 |
| `governor_common/checkpoint.py` | Engine checkpoints; the dataset fingerprinter moves to the DS pack | 1.3, 1.4 |
| `governor_common/readme.py` | DS context provider | 1.3 |
| `governor_server/server.py` | ds-tools server with native MCP tools. The `call_tool` dispatcher is dropped | 1.2 |
| `governor_server/tools/**`, `realmlp_worker.py`, `governor_common/csv_io.py` | ds-tools | 1.2 |
| `governor_server/state/*`, `jobs.py`, `security/sanitizer.py` | `governor-mcp-kit` | 1.1 |
| `domains/data_science/lifecycle.yaml` and prompts | DS domain pack. Roles replace `allowed_tools` | 1.3 |
| `tests/e2e/` (13 scenarios) | Parity suite | 1.8 |

## 5. Phases

### Phase 0: Foundations (M0)

**Goal:** a workspace where every port exists, each with a null or reference adapter and a contract suite, and where the unknowns that shape later phases have answers.

**0.1 Workspace and CI** (S)
- A `uv` workspace at the repository root on Python 3.12, with ruff, mypy (strict), pytest and pre-commit.
- Templates for a package (pyproject, src layout, tests) and for a service Dockerfile (slim base, non-root user, health check).
- import-linter contracts from section 9 of the architecture. The core imports nothing else in the workspace. Adapters and domains import only the core and the MCP kit.
- GitHub Actions for lint, type checks, unit tests, contract suites, import-linter and container builds.

**0.2 Spikes** (M, time-boxed, run alongside 0.3 to 0.6). Each spike ends in a decision record.

| Spike | Question to answer | Feeds |
|-------|--------------------|-------|
| S1 agentgateway MCP | Pin a release, then confirm each of these: JWT authentication against a remote JWKS; CEL access to custom claims (`jwt.role`, `jwt.deny`) and to `mcp.tool.target` and `mcp.tool.name`; `tools/list` filtering; the tool-name prefix format when targets are multiplexed; session affinity for a stateful target; what a denial looks like on the wire. | 0.5, 2.2, 2.3 |
| S2 agentgateway LLM and hooks | In the pinned release: is the `/v1/decisions` route there, with Jev translation? What contracts do the guardrail webhook and the MCP guardrail hook use? Does the LLM listener accept a JWT? Is the trace context propagated? | 3.3, 5.1, 6.1 |
| S3 Pydantic AI | Map every `PhaseHooks` point and `PhaseSpec` field to a real API: MCP over streamable HTTP with an auth header, tool-call interception, message injection, forced exit, usage limits, per-call usage. | 0.4, 7.1 |
| S4 Decision model access | Which endpoint we use for Jev (TypeSafe, OpenRouter or AIMLAPI); its latency on a guard-sized input; how it refuses; what it costs. | 5.1 |
| S5 RealMLP on Linux | Does GOVERNOR's macOS-only crash happen in a Linux container? Decide whether to keep the subprocess. | 1.2 |

If S1 shows that CEL cannot express the role policy, stop and revisit section 7.1 of the architecture before Phase 2. This is the plan's largest single risk.

**0.3 Core kernel** (M)
- A generic `Registry[T]` with entry-point groups and lazy loaders, generalized from GOVERNOR's `register_monitor`. An unknown adapter name is a startup error. When a known adapter fails to start, a fail-open port falls back to its null object and a fail-closed port stops the run.
- Typed configuration (pydantic-settings), plus a helper for building each service's composition root.
- An event bus (Observer) carrying the domain events in principle 6.
- Canonical types: messages, tool specs, tool results and cost.

**0.4 Ports and generic decorators** (M)
- Protocols, value types, and null or stub implementations for every port in section 6.
- The `PhaseHooks` and `PhaseGate` interface. Check it against spike S3 before freezing it.
- Decorators that wrap any port: timeout, circuit breaker, budget breaker and monitoring.

**0.5 Lifecycle and policy model** (M)
- The core lifecycle schema: phases, transitions, backtracking, roles (including per-goal role selection), model tiers, budgets, and an opaque `domain_config` block. `GoalConfig` is not ported into the core.
- The policy model: each role maps to a set of qualified tools (`target/tool`), plus the `deny` overlay and the engine role. Validation rejects unknown tools, agent roles that hold engine-only tools, and roles that no phase uses.

**0.6 Testkit** (M)
- A contract suite for each port, parameterized over adapters.
- A scripted LLM that returns canned completions in mr-governor's canonical format, a stub decision client and an in-memory event sink.
- A fake gateway: an in-process `ToolSession` that enforces the compiled policy model, for unit and contract tests.

**Exit:**
- Contract suites pass against the reference and null adapters.
- CI is green, including import-linter.
- Decision records for spikes S1 to S5 are merged.
- The hook interface is frozen.

### Phase 1: Domain split and containers (M1)

**Goal:** data science runs end to end as separate containers over HTTPS, on a core that knows nothing about data science. This is the largest phase.

**A refinement to the architecture.** In this plan, agentgateway joins in Phase 1 as a pass-through proxy for both its listeners, with no authentication or authorization yet. That has three benefits:
- The worker talks only to gateway URLs from the start.
- The worker never holds a provider API key.
- Phase 2 only adds checks. It doesn't change any routes.

**Order:** 1.1 comes first. Then 1.2, 1.3 and 1.6 can run in parallel, along with 1.4 and 1.5. 1.7 needs 1.2 and 1.5. Work on the parity harness (1.8) can start alongside 1.4.

**1.1 MCP kit** (M)
- Scaffolding for streamable-HTTP MCP servers: TLS, health and readiness endpoints.
- The state ledger (from `governor_server/state/`), the job manager for slow tools (from `jobs.py`), the input sanitizer (from `security/sanitizer.py`) and schema helpers.

**1.2 ds-tools server** (L)
- Each of the 73 tools in GOVERNOR's `_TOOL_TABLE` becomes a native MCP tool. The `call_tool` dispatcher and `list_phase_tools` are not ported.
- Port the tool modules, `schemas.py` and their unit tests. Tools in `_SLOW_TOOLS` become job tools.
- RealMLP and TabM fits run inside or outside a subprocess, as spike S5 decided.
- One container image, with one instance per run.

**1.3 Data-science domain pack** (L)
- **`lifecycle.yaml` in the new schema.** Generate roles from today's per-phase `allowed_tools`, then review them by hand. `GoalConfig` and `report_metrics` move into `domain_config`.
- **Prompts**, from `governor_client/domains/data_science/prompts/`.
- **Context providers:** the README block and the data-size guidance.
- **Phase gates:** the FE column cap, the past-peak redirect and the `resample` refusal augmentation.
- **Progress signal:** metric direction and the historic-best ledger key. This replaces the metric names hard-coded in `specialist.py`, `engine.py` and `runner.py`.
- **Outcome and report builder:** `best_config`, `target_metric_ever_computed`, plus the summary, narrative, leak detection and target detection now in `runner.py`.
- **Subject identity:** the dataset fingerprinter from `checkpoint.py`.

**1.4 Engine service** (L)
- Port `WorkflowEngine` from `engine.py`: the state machine, backtracking and directives. Stagnation and plateau detection now use the domain's progress signal.
- Checkpoints and resume, keyed by the domain's subject identity.
- A run API over HTTPS: submit, status, cancel and an event stream.
- The audit log and run records become event subscribers (from `security/audit.py`). They replace the specialist's 16 direct audit calls.

**1.5 Reference runtime and agent-worker** (L)
- Extract the tool-use loop from `specialist.py` into `governor-runtime`. Keep only the generic gates: silence, consecutive errors, invalid triggers, the tool-call limit and the loop guard (from `security/loop_guard.py`).
- The agent-worker service: `POST /phase-runs`, server-sent events and a `PhaseOutcome` at the end.
- An `llm-anthropic` adapter (from `anthropic_client.py`), pointed at the gateway's LLM listener.
- A `ToolSession` over streamable HTTP to the gateway's MCP listener.
- `TEMPORARY(phase-2)`: the worker filters the advertised tool list by role, exactly as GOVERNOR does today. This keeps parity with GOVERNOR. It provides no security, and Phase 2 deletes it.

**1.6 Phoenix** (S)
- The `monitor-phoenix` adapter and its tests, ported from `monitoring/phoenix.py`.
- An `infra/phoenix` project: container, persistent volume and configuration.

**1.7 Compose stack** (M)
- `infra/certs`: a local development CA and a certificate for each service.
- `infra/agentgateway`: a pass-through configuration that multiplexes ds-tools, plus an LLM listener that holds the provider key.
- `infra/compose`: the full stack from one `docker compose up`, with health checks and start order.
- `apps/mrg-cli`: submit a run, follow its events and fetch its results. This replaces the `governor` command in `runner.py`.

**1.8 Parity suite** (M)
- Port the e2e harness as a `ScriptedRuntime`, an `AgentRuntime` that replays canned tool calls through the real gateway. The 13 scenarios then exercise the real engine, gateway and ds-tools.
- Run it in CI against the compose stack. A live smoke test (one run on a real model) runs on demand.

**Exit:**
- The 13 scripted scenarios pass in compose.
- `grep -ri "data.science" packages/` finds nothing.
- The worker's environment holds no provider key and no third-party credential.

### Phase 2: Gateway enforcement (M2)

**Goal:** agentgateway enforces tool access by role, and nothing else does.

**2.1 Identity** (M)
- An `identity-local` adapter: the signing key on an engine volume, JWKS over HTTPS, and key rotation with overlapping keys.
- One token per phase visit, with the claims in section 7.1 (`role`, `deny`, `mem_scope`, `run_id` and audiences) and a lifetime measured in minutes.
- A refresh endpoint that renews tokens only for the active phase visit, plus an engine token for control-plane tools.

**2.2 Policy compiler** (M)
- A `gateway-agentgateway` adapter that compiles roles into CEL rules, including the `deny` overlay and the engine role, in the schema that spike S1 confirmed.
- `mrg policy compile` writes the gateway configuration. CI fails if the checked-in configuration is out of date with the lifecycle files.

**2.3 Gateway configuration** (S)
- JWT authentication on the MCP listener against the engine's JWKS.
- The compiled authorization rules and `tools/list` filtering.
- Session affinity to the run's ds-tools container.

**2.4 Worker and engine changes** (S)
- The worker sends the phase token as a bearer token and turns a 403 into an error tool result.
- The engine's control-plane calls go through the gateway with the engine token.
- Delete every `TEMPORARY(phase-2)` shim. A test fails if the marker is still anywhere in the code.

**2.5 Network isolation** (S)
- Set up the compose networks so that only agentgateway can reach ds-tools (and memory-service later), and the worker can reach only the engine and the gateway.

**2.6 Security test suite** (M)
- Negative tests against the real gateway. Each of these must fail:
  - a call outside the role;
  - a call to a tool that `tools/list` didn't advertise;
  - a call with an expired token, the wrong audience or a bad signature;
  - a call with a token from a finished phase visit;
  - a call to a tool on the token's `deny` list;
  - an agent token calling an engine-only tool;
  - a direct connection to ds-tools.
- The testkit's fake gateway runs the same cases, which proves it enforces the same policy as the real gateway.

**Exit:**
- An out-of-role tool call returns 403 at the gateway, with no change to the worker's code.
- No network route reaches ds-tools except through the gateway.
- The parity suite still passes.

### Phase 3: LLM gateway (M3)

**Goal:** models switch through configuration, and every model call shows up in Phoenix under its phase.

**3.1 Bridge** (M)
- `ModelClient` × `WireProtocol` (`AnthropicMessages`, `OpenAIChat`) × `Endpoint`.
- An `llm-openai` adapter. Run the contract suite against both protocols.

**3.2 Model tiers and catalog** (S)
- Tiers (`fast`, `standard`, `reasoning`) in the lifecycle, bound to model ids in run configuration.
- `models.py` becomes a catalog of pricing and capabilities. Cache markers and thinking settings go only to models that support them.

**3.3 LLM listener** (M)
- Provider routes and failover in agentgateway.
- The listener requires the phase token, limits which tiers each role may use, and applies rate and token limits where the gateway supports them.
- Cost is attributed to the run and the role.

**3.4 Trace propagation** (S)
- Add `Monitor.inject(carrier)`. The engine passes its phase span context in the phase-run request, and the worker injects `traceparent` into its gateway calls.
- Check in Phoenix that the gateway's spans nest under the phase spans.

**3.5 Worker resilience** (S)
- Request timeout, circuit breaker and budget breaker decorators on `ModelClient`. Retries and failover stay at the gateway.

**3.6 Mock provider** (S)
- A `mock-llm` container in the testkit that serves scripted completions on both wire protocols. The reference runtime (and Pydantic AI later) can then run the parity scenarios through the real LLM gateway without spending tokens.

**Exit:**
- The same run on two providers differs only in configuration.
- Gateway spans nest under phase spans in Phoenix.

### Phase 4: Memory (M4)

**Goal:** runs learn from earlier runs, through engine priming and agent recall.

**4.1 memory-service** (M)
- An MCP server with the `recall_memory` and `remember` tools and a filesystem (JSONL) `MemoryStore`.
- It validates the forwarded token itself and takes the scope from the token's `mem_scope` claim.
- It sits behind the gateway with the same network isolation as ds-tools.

**4.2 Domain memory policy** (M)
- The DS `MemoryPolicy` decides:
  - which facts to distill after each phase and each run;
  - the subject identity, which is the dataset fingerprint;
  - how recalled items render in a prompt.
- It builds on GOVERNOR's `designs/cross-run-memory.md`.

**4.3 Engine priming and the outbox** (M)
- At phase start, the engine recalls memories under its engine role and adds them to the prompt as a labelled section.
- Distilled facts go through a SQLite outbox on a volume, with idempotency keys (`run_id/phase/seq`).
- The memory service buffers its own writes to the backing store.

**4.4 Agent recall** (S)
- Add `memory/recall_memory` to the DS roles that should have it, and add prompt guidance on when to call it. Then recompile the policy.

**4.5 Mem0** (M)
- A `memory-mem0` adapter that passes the `MemoryStore` contract suite, and an `infra/mem0` project.
- A `CompositeMemoryStore` writes to both the filesystem and Mem0 during the migration.

**4.6 Backfill** (S, optional)
- A one-off importer that reads GOVERNOR `results/` directories and writes the distilled facts, so mr-governor starts with history.

**4.7 Zep/Graphiti** (M, can come after Phase 8)
- A `memory-zep` adapter, to prove that the port fits a graph store.

**Exit:**
- A second run on the same dataset recalls the first run's facts, both through priming and through an agent call.
- The run still succeeds with Mem0 stopped.

### Phase 5: Decision models (M5)

**Goal:** decision models are a configured capability with calibrated thresholds.

**5.1 Decisions API adapter** (M)
- A `decisions-api` adapter that calls the LLM gateway's `/v1/decisions` route, with tight timeouts and a circuit breaker.
- `Refused` covers both a refusal from the API and agentgateway's 502 on a refused translation.

**5.2 LLM judge and fallback chain** (S)
- A `decisions-llm-judge` adapter that uses structured output on any chat model.
- A fallback decorator that tries the decision model, then the LLM judge, then the use's fail mode.

**5.3 Question catalog** (S)
- Questions are versioned data: name, type, instructions, choices or levels, and version.
- Core questions live in `governor-core` and DS questions in the domain pack. Questions are reviewed like prompts.

**5.4 Policies and calibration** (M)
- A `DecisionPolicy` for each use: thresholds, the uncertain band, the action on refusal, and escalation.
- Calibration records, one per (question version, model) pair.
- `mrg decisions calibrate` builds a Phoenix dataset from traces and fits the thresholds.
- Startup fails if a binding has no calibration record.

**5.5 Transition check** (S)
- Advisory only: after each `success` signal, the engine asks the question and flags the phase span. Nothing is blocked yet.

**5.6 Memory triage** (S, needs Phase 4)
- For each write, memory-service asks whether the item is durable and specific and whether it contains personal data. It then stores, redacts or drops the item.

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
- Gives each guard a timeout budget and fails closed.

**6.2 Deterministic guards and Presidio** (M)
- Regex rules, allowlists and size limits.
- `guard-presidio` for PII (G2, G5, G6).

**6.3 Classifier and judge** (M)
- A decision-model guard for injection and secret disclosure (G1, G3), using questions and calibration from Phase 5.
- An LLM judge for the uncertain band.
- `guard-promptguard` as the fully local alternative.

**6.4 Shadow mode, then enforcement** (M)
- Verdicts are recorded as span events in Phoenix.
- A red-team set (seeded README injections, poisoned tool results, secret leaks) plus real runs measure the false-positive rate.
- Then G1 and G2 switch to enforcement.
- LLM calls behind content-modifying response guards stay non-streaming.

**6.5 Memory and output guards** (S)
- G5 runs in memory-service.
- G6 runs as the DS output guard in the engine, before reports and artifacts are written.

**6.6 Pinned tool catalog (G7)** (M)
- Policy compilation snapshots each target's tool names, descriptions and schemas, with hashes.
- Engine preflight lists the tools through the gateway and compares them with the snapshot.
- `mrg catalog approve` re-approves a changed catalog.

**6.7 Risky tool calls (G4)** (S)
- The domain pack marks its risky tools. The MCP guardrail hook sends calls to them to the guard service for a decision-model check.

**6.8 Bedrock Guardrails** (S, optional)
- For teams that want a managed service, add Bedrock Guardrails as an extra link. It can be the `guard-bedrock` adapter or the gateway's native integration.

**Exit:**
- Verdicts show in Phoenix.
- A seeded injection in a README is blocked.
- A changed tool description fails preflight.

### Phase 7: Pydantic AI runtime (M7)

**Goal:** a third-party harness runs phases behind the same port, or we know exactly why it cannot.

**7.1 Adapter** (M)
- A `runtime-pydantic-ai` adapter, built on the API mapping that spike S3 recorded:
  - an MCP toolset over streamable HTTP, carrying the phase token;
  - a model provider pointed at the LLM gateway;
  - `signal_transition` as the structured output;
  - usage limits for budgets;
  - tool-call interception for gates;
  - a history processor for injecting messages mid-loop.

**7.2 Capability declaration** (S)
- The adapter declares which hooks it honours. At startup, the engine refuses a domain whose gates the runtime cannot honour.

**7.3 Contract and parity runs** (S)
- Run the runtime contract suite and the parity scenarios through `mock-llm`.

**7.4 Comparison** (S)
- Run a few live scenarios on both runtimes. Compare cost, turns, outcome and trace quality, and write up the result as a decision record.

**Exit:**
- The adapter passes the runtime contract suite, or a decision record lists the hooks it cannot honour.

### Phase 8: Second domain (M8)

**Goal:** prove that the core is domain-free.

**8.1 Domain spec** (S)
- Choose and specify the domain (the architecture suggests document research): phases, roles, tools and a fitness measure.

**8.2 Tool servers** (M)
- The domain's own MCP server, built on the MCP kit.
- One third-party MCP server behind the gateway. The gateway brokers its credentials, and its tools join the pinned catalog.

**8.3 Domain pack** (M)
- Lifecycle, roles, prompts, gates, progress signal, memory policy, output guard and Phoenix evals.

**8.4 Leak review** (S)
- Any change this domain needs in `governor-core` counts as a leak. For each one: fix it properly in the core, record it, and add a test that would have caught it.

**Exit:**
- The second domain runs end to end in compose with no change to `governor-core`.

## 6. Testing strategy

| Layer | What it proves | When it runs |
|-------|----------------|--------------|
| Unit | Logic inside one package | Every pull request |
| Contract | Every adapter honours its port | Every pull request |
| Component | One service in its container, with fakes for its neighbours | Every pull request |
| Parity | GOVERNOR's 13 scripted scenarios through the real stack | Every pull request, from Phase 1 |
| Security | Negative authorization tests against the real gateway (from Phase 2) and the red-team guard set (from Phase 6) | Every pull request |
| Live smoke | One run on a real model for each domain | On demand and nightly |

## 7. Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| agentgateway's CEL cannot express the role policy, or its config schema changes between releases | Phase 2 needs a redesign | Spike S1 before Phase 2, and a pinned version. The policy compiler is the only code that knows the schema |
| Decisions API support exists only in nightly builds | Phase 5 blocks on the gateway | Use a nightly build in development only. Where a release build is needed, use the LLM-judge adapter, which works through any gateway |
| Phase 1 takes longer than estimated | Everything after it slips | Land subphases independently. Start the parity harness early, so progress can be measured |
| Pydantic AI cannot honour a gate | Phase 7 delivers only part of its goal | The capability declaration and the startup check catch it. The reference runtime stays the default |
| A stateful ds-tools container loses session affinity at the gateway | Ledger state is lost mid-run | Spike S1 tests affinity. One container per run limits the damage |
| Calibration needs data that exists only after real runs | Thresholds are guesses | Advisory checks and shadow mode collect data before anything blocks |
| Guard false positives block real work | Runs fail | Shadow mode first, and a false-positive target for each guard before enforcement |
| Model spend during development | Cost | `ScriptedRuntime` and `mock-llm` in CI; live runs only on demand |

## 8. Defaults taken from the architecture's open questions

This plan adopts the recommendations in section 11 of the architecture:
- Jev is the first decision-model binding.
- The transition check stays advisory until it is calibrated.
- Mem0 comes before Zep.
- Each run gets its own ds-tools container.
- Each phase gets one role by default.
- No argument-level rules for now.
- The guard chain is local by default, with Bedrock Guardrails optional.
- Python 3.12 with `uv`.

A stdio-only third-party server is allowed only inside its own container that exposes HTTP. Phase 8 is the first phase that might need one. Spike S5 settles the RealMLP subprocess question.

The plan adds two things the architecture doesn't specify:
- agentgateway joins in Phase 1 as a pass-through proxy.
- A temporary tool filter runs in the worker during Phase 1 only.

Both appear in the Phase 1 section above.
