# mr-governor

A reference architecture for agentic programs. mr-governor is a phase-gated, tool-constrained workflow engine. Every capability (agent harness, models, tools, memory, guardrails, decision models and observability) sits behind a pluggable interface, and tool access is enforced at the gateway rather than in the agent.

## The name

mr-governor is the successor to GOVERNOR, which stands for **G**oal-**O**riented **V**ariable **E**xecution & **R**ecursive **N**ode **O**rchestration **R**untime.

The "Mr." is a hat tip to Mel Brooks and the *Spaceballs* scene where Dark Helmet mixes up the coffee machine and the radar: Mr. Coffee and Mr. Radar.

## Status

Shipped so far (each line dated):

- 2026-12-27: the reference architecture and implementation plan (approved).
- 2026-12-27: spike S4, decision model access (finished 2026-12-28 with a TypeSafe key: accepted, TypeSafe through agentgateway's `typesafe` preset, `jev-1.16.0`; p99 about 250 ms on guard-sized inputs).
- 2026-12-27: spikes S1 and S2, agentgateway MCP and LLM.
- 2026-12-27: subphase 0.1, the `uv` workspace, its checks and CI, with skeleton `governor-core` and `governor-testkit` packages.
- 2026-12-27: subphase 0.6, the testkit: a contract suite for every port (passing against the null and stub adapters), the fake gateway, a scripted LLM and fakes for the other ports.
- 2026-12-27: spikes S3 and S5, Pydantic AI against the port, and RealMLP on Linux with child-process costs.
- 2026-12-27: subphase 1.4, the engine service: the workflow engine in `governor-core` (state machine, backtrack cap, stagnation, checkpoints, resume and restart) and `services/engine` with its run API, HTTP phase dispatcher and audit recorder.
- 2026-12-27: subphase 1.5, the reference runtime (`governor-runtime`, with a `ToolSession` over MCP streamable HTTP), the core's generic gates, the `llm-anthropic` adapter and the agent-worker service.
- 2026-12-27: subphase 1.1, the MCP kit (`governor-mcp-kit`): native MCP tools over HTTPS with a health probe, the state ledger with atomic per-call writes, jobs in threads or spawned child processes with real cancellation, the visit fence, checkpoint tools, schema helpers and a `RunStore` client.
- 2026-12-27: subphase 1.6, Phoenix: the span contract in `governor_core.telemetry`, the `monitor-phoenix` adapter, the data-science pack's Phoenix eval definitions with a contract test per span filter, and the `infra/phoenix` container (TLS, persistent volume).
- 2026-12-27: subphase 1.3, the data-science domain pack: lifecycle, prompts, gates, engine policy, progress signal and outcome, against a stand-in ds-tools catalog.
- 2026-12-27: engine follow-ups to 1.4 and 1.5: run and phase spans by the span contract with the domain's run-span attributes, tool spans in the worker, per-goal prompts and best-seen metrics across visits.
- 2026-12-27: subphase 1.9, the run launcher and run store: the `launcher-docker` adapter (per-run containers by digest, run-store mounts isolated by run, health wait, agentgateway per-run endpoints) and the `runstore-fs` adapter (atomic writes, the plan's three trees), with checkpoint pruning in the engine.
- 2026-12-27: subphase 1.10, the minimal `example` domain pack (`domains/example`): a two-phase lifecycle, its own `notes` MCP server on the kit with a container image, prompts, a gate, a progress signal, an engine policy and outcome telemetry; the reference pack for the `DomainPack` contract suite, with end-to-end runs through the engine and the reference runtime.
- 2026-12-27: subphase 1.2, the ds-tools server (`domains/ds-tools`): GOVERNOR's 73 data-science tools as native MCP tools on the kit, long fits as killable child jobs, the engine-only inspection and seeding tools, structured results the pack's gates read, and its HTTPS image started as the launcher does.
- 2026-12-27: subphase 1.7, the compose stack (`infra/compose`, `make stack-up`): a development CA, agentgateway as a pass-through MCP and LLM gateway holding the provider key, the engine with the Docker launcher and the run-store volume, the agent-worker, Phoenix and a mock model; the `mrg` command line (`apps/mrg-cli`); an example run and a data-science run pass through it (`make stack-test`).
- 2026-12-27: subphase 1.8, the parity suite (`domains/ds-tools/tests/parity`): GOVERNOR's 12 scripted scenarios and four new ones (group column, resample undo, resample refusal with a spent budget, last-chance blend) on the engine service, the reference runtime and a real ds-tools server behind the fake gateway, in process and over HTTP through the real agent worker, and eight of them through the compose stack (`make stack-test MRG_DOMAIN=data-science`).
- 2026-12-27: subphase 2.1, identity: the `identity-local` adapter (RS256 phase tokens with a `kid`, keys on the engine's volume, rotation with overlapping keys), the engine's JWKS and token refresh endpoints, `VisitTokens` in the core (phase tokens that live minutes and never past the visit's deadline, renewed only for the open visit within the budget the `CallLog` records; the engine and catalog tokens), and the worker's refresh at half-life (decision record 0011).
- 2026-12-27: subphase 2.5, network isolation (`infra/compose`, `launcher-docker`): each run's tool server on an internal network of its own with only the gateway, the gateway's MCP and LLM listeners bound to its control-network address, its admin API on a Unix socket only the engine mounts, and internal networks for the worker; a compose test checks every denied path from inside the containers.
- 2026-12-28: subphase 3.6, the mock provider (`governor_testkit.mock_llm`, `infra/mock-llm`): scripted completions on Anthropic's Messages API and OpenAI's Chat Completions API from one script, with scriptable stop reasons and provider errors; agentgateway routes `claude-*` and `gpt-*` models to it in the compose stack, and the example domain's end-to-end tests also run through the real `llm-anthropic` adapter against it.
- 2026-12-27: subphase 3.2, the model catalog (`governor_core.model_catalog`): the only price list, with the current Haiku, Sonnet and Opus models priced from Anthropic's pricing page, per-model capabilities that gate cache markers and thinking settings, and engine preflight that refuses a run binding a model the catalog cannot price.
- 2026-12-27: subphase 2.2, the policy compiler (`adapters/gateway-agentgateway`): each domain's roles, `deny` overlay, run binding and tool-call budgets compiled into agentgateway policy by `mrg policy compile` (checked in under `infra/agentgateway/policy/`, kept current by `make policy-check`), and the policy suite (`make policy-test`), which runs it in a real agentgateway in front of two runs' stub targets. Not yet loaded by the compose stack (2.3).
- 2026-12-27: subphase 3.5, worker resilience: the agent worker wraps its model in a per-call timeout and a circuit breaker from settings, the reference runtime meters every model call through the budget breaker, and model calls under a cost budget run one at a time, so a visit overshoots it by at most one call.
- 2026-12-28: subphase 5.1, the Decisions API adapter (`adapters/decisions-api`): `DecisionClient` over the gateway's `/v1/decisions` route in the OpenAI Decisions shape, with a 1 s timeout, a circuit breaker, the status mapping from decision 0004 (the gateway's 502 is a failure, not a refusal), cost metered from the catalog and TypeSafe's request id on the `DECISION` span; checked live against Jev 1.16.0 through agentgateway's `typesafe` preset on loopback (decision record 0015).
- 2026-12-28: subphase 7.1, the Pydantic AI runtime (`adapters/runtime-pydantic-ai`): an `AgentRuntime` on Pydantic AI 2.84 with every gate point, the visit's `ToolSession` as its toolset, the finish tool as structured output, the core's budget ledger, and the Anthropic model over the gateway's LLM listener; passes the runtime contract suite, and ran one live Haiku 5.5 visit through agentgateway (decision record 0016). Not yet selectable in the worker (7.2).
- 2026-12-28: subphase 5.2, the LLM judge and the decision fallback chain: the `decisions-llm-judge` adapter (`adapters/decisions-llm-judge`), any chat model through the gateway's LLM listener answering typed questions as validated JSON, and `DecisionFallback` in the core (decision model, then judge, then the use's fail mode); checked live on Haiku 5.5 through agentgateway on loopback (decision record 0017).

Decision records are in [`docs/decisions/`](docs/decisions/). Start with the [reference architecture](docs/design/reference-architecture.md), then read the [implementation plan](docs/design/implementation-plan.md).

To work on the code, see [contributing](docs/contributing.md): `uv sync --all-packages`, then `make build`.
