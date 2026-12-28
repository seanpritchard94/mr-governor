# mr-governor: Reference Architecture for Agentic Programs

**Status:** Approved 2026-12-27 · **Audience:** principal engineer · **Date:** 2026-12-27

This is the target design, not a record of what is built. Build status is in the [README](../../README.md), and decisions taken since approval are in [`docs/decisions/`](../decisions/).

## 1. Summary

mr-governor turns GOVERNOR (a phase-gated, tool-constrained agent workflow engine) into a reference architecture for agentic programs. The next capabilities are an MCP gateway, cross-run memory, an LLM gateway, decision models, a pluggable agent harness and guardrails. The design rests on these decisions:

1. **The gateway is the only enforcement point for tool access.** Each phase visit gets its own short-lived signed token, and that token carries a **role**. agentgateway authorizes every MCP call by role, with policy compiled from `lifecycle.yaml`. The agent worker is untrusted: no security control depends on code running there.
2. **Decision models are a first-class, pluggable capability.** Models that return typed, probabilistic answers instead of text (TypeSafe's Jev and others on the OpenAI Decisions API, routed through agentgateway) handle the many small judgements an agentic program makes: guard classification, transition checks, memory triage and model routing. Which model answers is a configuration binding, and each use owns its thresholds.
3. **Every service runs in its own container, and every hop between containers is HTTP(S).** Stdio never crosses a container boundary. The engine (control plane) and the agent worker (data plane) are separate containers, so the worker never holds a signing key or a third-party credential.
4. **Ports and adapters everywhere.** The core defines small interfaces (ports). Each vendor is an adapter in its own package, found through Python entry points. The existing `Monitor` strategy in GOVERNOR is the template.
5. **Thin harness, thick platform.** Tool access, guardrails, model routing, memory and telemetry live in the gateways and services, which keeps the agent loop small enough to swap. Pydantic AI is the first third-party harness to try.

Data science becomes one **domain pack** among many. A domain can put several MCP servers (its own and third-party) behind the gateway. The core does not know what a model, a dataset or a metric is.

## 2. What GOVERNOR does today, and where it falls short

GOVERNOR runs a lifecycle graph (`EDA → Cleaning → … → Evaluation`, with backtracking). A `Governor` orchestrator hands each phase to a `Specialist`, which runs the LLM tool-use loop against an MCP tool server over stdio. Monitoring already follows the target pattern: a `Monitor` protocol, a lazy-loading provider registry, a `NoopMonitor` null object and a `MonitoredLLMClient` decorator.

| # | Problem | Evidence in GOVERNOR |
|---|---------|----------------------|
| P1 | **Phase gating is client-side and advisory.** The server exposes a single `call_tool(tool_name, params)` meta-tool that dispatches any registered tool, whatever the active phase. The only gate is that the client shows the model the phase's tool list. A gateway could not help either, because every call looks like `call_tool`. | `governor_server/server.py`, `call_tool` and `list_phase_tools` |
| P2 | **Domain logic has leaked into the framework.** `specialist.py` is 2,200 lines. It hard-codes feature-engineering caps, the `resample` refusal signature, model-family advice by row count, metric direction (`"rmse"`, `"loss"`), the `Modeling`/`Tuning` phase names and the `_historic_best_config` ledger key. `GoalConfig` (modeling and tuning tools, report metrics) sits in the core lifecycle schema, and `WorkflowResult` carries `best_config` and `target_metric_ever_computed`. | `orchestration/specialist.py`, `governor_common/lifecycle.py`, `governor_common/_types.py` |
| P3 | **Cross-cutting concerns are wired into the loop.** The specialist makes 16 direct audit calls and opens monitor spans inline. The LLM client is Anthropic-only, with pricing in a client-side table. | `specialist.py`, `anthropic_client.py`, `models.py` |
| P4 | **Memory is a set of directories.** Checkpoints are keyed by dataset fingerprint, and results directories hold summaries and audit logs. There is no recall abstraction, and the agent cannot ask for relevant history. | `governor_common/checkpoint.py`, `results/` |
| P5 | **No guardrails beyond schema validation.** The dataset README is injected into every phase prompt as "authoritative guidance", and tool results flow back to the model unscreened. Both are indirect prompt-injection paths. | `specialist.py`, README context block |

## 3. Goals and non-goals

**Goals**

- Every capability can be swapped through configuration, with no core code changes.
- A domain-agnostic core, proven by a second, deliberately small domain.
- Every security control is enforced outside the agent worker.
- Every process runs in a container, and all traffic between containers uses HTTP(S). The full stack starts with one `docker compose up`, and each third-party service lives in its own project.
- Each port ships with a contract test suite that every adapter must pass.

**Non-goals for this phase:** Kubernetes deployment, multi-tenant hosting, A2A (agent-to-agent) protocols, a UI, and running more than one domain in a single workflow.

## 4. Principles

1. **The client is not a security boundary.** The agent worker holds only a phase token. It has no signing keys, no third-party credentials and no authorization logic. A compromised worker can do no more than its current role allows, and only until the token expires.
2. **Narrow, never widen.** Runtime context (the token's `deny` list, backtrack directives) can only remove permissions that the role grants. It can never add one.
3. **Probabilities advise; policy decides.** A decision model's answer can deny, escalate or advise. It never grants a permission the role policy withholds, and every use states its own thresholds.
4. **Depend on ports, never on vendors.** Vendor types never cross a port, so adapters double as anti-corruption layers.
5. **Null object by default, except for security.** Observability and memory ports have no-op defaults and fail open. Authorization and guard ports have no "off" mode in the reference stack, and they fail closed.
6. **Events for cross-cutting concerns.** The engine and worker publish domain events (`PhaseStarted`, `ToolCalled`, `PhaseFinished`, `RunFinished`). Audit, monitoring and memory subscribe (Observer), so the loop never calls them directly. Events from the worker are untrusted, so the audit record of tool and model calls comes from the gateway (section 7.1), and worker events are checked against it.
7. **One composition root per container.** Only a service's entrypoint wires concrete adapters into ports (dependency injection). No module looks up a global.

## 5. System view

Each box is a container. agentgateway plays two logical roles here, MCP gateway and LLM gateway, as two listeners in one container. They are separate ports, so either could move to another product (for example LiteLLM for models) without touching the other.

```mermaid
flowchart LR
  CLI["mrg CLI"] -->|"HTTPS: submit run"| ENG
  subgraph CTRL["Control plane"]
    ENG["engine<br/>lifecycle state machine<br/>token issuer + JWKS<br/>tool-server launcher<br/>memory outbox"]
  end
  subgraph DATA["Data plane (untrusted)"]
    WRK["agent-worker<br/>reference runtime or Pydantic AI<br/>phase gates"]
  end
  subgraph GWY["agentgateway"]
    MCPGW["MCP listener<br/>JWT verify, role-based tool authz"]
    LLMGW["LLM listener<br/>routing, failover, prompt guards"]
  end
  subgraph TARGETS["MCP targets"]
    DST["ds-tools<br/>state ledger"]
    MEMS["memory-service<br/>MemoryStore strategy"]
    EXT["third-party MCP servers"]
  end
  MEMB["Mem0 / Zep store"]
  GRD["guard-service"]
  PHX["Phoenix"]
  PROV["model providers<br/>chat and decision models"]

  ENG -->|"HTTPS phase-run API:<br/>spec + token in, events out"| WRK
  WRK -->|"MCP over HTTPS + phase token"| MCPGW
  ENG -->|"MCP over HTTPS + engine token"| MCPGW
  WRK -->|"HTTPS + phase token"| LLMGW
  MCPGW -->|"JWKS over HTTPS"| ENG
  MCPGW <-->|"MCP guardrail hook"| GRD
  MCPGW -->|"MCP over HTTPS"| DST
  MCPGW -->|"MCP over HTTPS"| MEMS
  MCPGW -->|"MCP over HTTPS + upstream credentials"| EXT
  MEMS --> MEMB
  LLMGW <-->|"guardrail webhook"| GRD
  LLMGW --> PROV
  GRD -->|"/v1/decisions"| LLMGW
  ENG -->|"/v1/decisions"| LLMGW
  MEMS -->|"/v1/decisions"| LLMGW
  ENG -.->|OTLP| PHX
  WRK -.->|OTLP| PHX
  MCPGW -.->|OTLP| PHX
  LLMGW -.->|OTLP| PHX
```

Both the agent and the engine reach memory through the MCP gateway. The agent recalls what it needs during a phase, and the engine primes each phase and writes distilled facts at the end. The engine also reaches its control-plane tools (dataset inspection, run configuration, checkpoints) through the gateway, under its own engine role, which no agent role ever receives.

The engine, the guard service and the memory service call decision models through the LLM gateway's `/v1/decisions` route (section 7.3).

### Package dependencies

```mermaid
flowchart TB
  SVC["services/*<br/>(engine, agent-worker, memory-service, guard-service)<br/>composition roots"] --> CORE
  SVC --> ADP
  SVC --> DOM
  DOM["domains/*<br/>(data-science, example)"] --> CORE
  ADP["adapters/*<br/>(phoenix, mem0, zep, anthropic, openai, decisions-api, pydantic-ai, agentgateway, ...)"] --> CORE
  CORE["governor-core<br/>engine, lifecycle, policy model, ports, events, registry"]
```

The core depends on nothing above it. An import-linter contract enforces this in CI.

## 6. Ports

| Port | Responsibility | Reference adapter | Next adapters | Patterns |
|------|----------------|-------------------|---------------|----------|
| `AgentRuntime` | Run one phase visit to a transition | Reference runtime (the Specialist loop without domain logic) | Pydantic AI | Strategy, Adapter |
| `ModelClient` | One completion in mr-governor's canonical message format | Anthropic protocol via the LLM gateway | OpenAI-compatible protocol | Bridge (client × wire protocol), Decorator (monitoring, circuit breaker, budget) |
| `ToolSession` | List and call tools over MCP | MCP over HTTPS to the MCP gateway (there is no gateway-less mode) | | Proxy |
| `ToolServerLauncher` | Start a run's stateful tool servers, register them with the gateway under the run's id and remove them when the run ends (section 7.1) | Docker Engine API (compose) | Kubernetes | Strategy |
| `RunStore` | Run records and artifacts: audit log, phase records, checkpoints, out-of-fold predictions, deliverables (section 7.5) | Directories on a shared volume: run records, artifacts and checkpoints, each split by run (section 7.1) | Object storage | Strategy, Repository |
| `CredentialIssuer` | Mint role-bearing phase tokens and publish the JWKS | Engine-local signing key | Keycloak or another IdP via token exchange; KMS-held keys | Strategy |
| `PolicyCompiler` | Compile lifecycle roles and budgets into gateway configuration | agentgateway CEL | Another MCP gateway, if one is adopted | Builder |
| `CallLog` | Read the gateway's record of each tool and model call, with its usage, by token `sub` (section 7.1) | agentgateway access log, streamed | OpenTelemetry Collector; another gateway | Adapter |
| `DecisionClient` | Ask typed questions and get probabilities back (section 7.3) | Decisions API through the LLM gateway (Jev by default) | LLM judge with structured output (any chat model) | Strategy, Adapter |
| `MemoryStore` | Store and search learned items (inside the memory service) | Filesystem (JSONL) | Mem0, then Zep/Graphiti | Strategy, Composite, Decorator |
| `Guard` | Allow, redact or block one piece of content (inside the guard service) | Deterministic rules | Presidio, Prompt Guard 2, Bedrock Guardrails | Chain of Responsibility |
| `Monitor` | Spans and telemetry (already exists) | `NoopMonitor` | Phoenix | Strategy, Null Object |
| `DomainPack` | Everything domain-specific (section 7.8) | `example` domain | `data-science` | Plugin, Abstract Factory |

**Registry.** GOVERNOR's `register_monitor` pattern becomes a generic `Registry[T]`. Each port has its own entry-point group (`governor.memory`, `governor.decisions`, ...). Loaders import vendor modules lazily, so an adapter's SDK is needed only when configuration selects it. An unknown name is a configuration error, raised at startup. When a known adapter fails to start, an observability or memory port falls back to its null object. An authorization or guard port stops the run before any paid call is made (principle 5).

## 7. Capability designs

### 7.1 Identity and tool access at the MCP gateway

**Tool server changes.** Each domain tool becomes a first-class MCP tool, served over streamable HTTP from its own container. With the `call_tool` dispatcher gone, the gateway can see and authorize every call by tool name (P1). The gateway also filters `tools/list` by role, so `list_phase_tools` goes away.

**Roles.** Each lifecycle phase declares the role its agent runs as. Roles and their tools are declared in the lifecycle, and the lifecycle remains the single source of truth. A role can name a goal's tool list (for example `$goal.modeling_tools`) instead of copying it. The lifecycle loader expands such a role into one plain role per goal (`ds.modeling.classification`, `ds.modeling.forecasting`, ...), and the phase gets the role for the run's goal. The policy compiler and the tokens therefore only ever see plain roles, and a token's `role` claim alone decides its tools. An engine role (`kind: engine`) is never assigned to a phase. It holds the core's control-plane tools plus the tools that the domain's `EnginePolicy` declares it calls (section 7.8).

```yaml
roles:
  ds.cleaning: { tools: [ds-tools/list_datasets, ds-tools/get_stats, ds-tools/cast_dtype, memory/recall_memory] }
  ds.modeling: { tools: [$goal.modeling_tools, memory/recall_memory] }  # expands to ds.modeling.<goal>
  ds.engine:   { kind: engine, tools: [ds-tools/save_checkpoint, memory/recall_memory, memory/remember] }  # plus the tools the DS EnginePolicy declares (section 7.8)
phases:
  - id: Cleaning
    role: ds.cleaning
  - id: Modeling
    role: ds.modeling                    # the run's goal picks ds.modeling.<goal>
```

**Phase tokens.** When a phase visit starts, the engine mints a JWT for that visit and sends it to the worker in the phase-run request. The token says which role the agent holds. It does not list tools:

```json
{ "iss": "https://engine.mrg.local", "aud": ["mcp-gateway", "llm-gateway"],
  "sub": "run-20261227-1a2b/phase-7", "run_id": "run-20261227-1a2b",
  "role": "ds.cleaning", "deny": ["ds-tools/resample"],
  "mem_scope": "data-science:dataset-3f9c", "exp": 1798380000, "jti": "…" }
```

- **Lifetime.** Tokens live for minutes, not hours. The worker refreshes through the engine, and the engine refreshes only while that phase visit is active, before the visit's deadline and within its budget. The deadline comes from the lifecycle's budgets. The budget is checked against what the gateway recorded for the token's `sub` (the `CallLog` port, which the audit below also reads), not against what the worker reports. When the phase transitions, the deadline passes or the budget is spent, refresh stops and the token dies within its TTL, so a hung or compromised worker cannot extend a phase visit.
- **Budgets between refreshes.** Where the gateway supports limits keyed by the token's `sub`, the policy compiler emits them from the same lifecycle budgets, and the gateway refuses the next call once a budget is spent. Where it does not, a worker can overspend by at most one token lifetime.
- **Hardening.** Sender-constrained tokens (bound to the worker's mTLS certificate) can be added later.
- **Why a role and not a tool list.** The role-to-tools mapping stays in one reviewable policy. A buggy or compromised issuer cannot invent permissions the policy does not contain, and changing a role's tools does not change the token format.
- **`deny`** carries `forbidden_tools` from backtrack directives. It can only narrow (principle 2).
- **The engine's own token** is minted per run and carries the run's `run_id` and `mem_scope`, with an engine role for control-plane tools, memory recall for priming, and memory writes. Agent roles never include the control-plane tools or memory writes.
- **The catalog token** carries the `catalog` role, which lists tools (section 7.2). It lives for seconds, only the engine holds it, and it is never sent to a worker.

**Enforcement.** agentgateway verifies the token against the engine's JWKS (fetched over HTTPS), filters `tools/list` and authorizes each `tools/call` against the role policy. Denials return HTTP 403. The worker does no authorization of its own. It turns a 403 into an error tool result, so the model can recover the same way it recovers from any other refusal.

The policy compiler turns each role into an inline CEL rule:

```yaml
# Generated from lifecycle.yaml. Illustrative only: the exact schema depends on the agentgateway version.
mcpAuthorization:
  rules:
    - >-
      jwt.role == "ds.cleaning"
      && mcp.tool.target + "/" + mcp.tool.name in ["ds-tools/list_datasets", "ds-tools/get_stats", "ds-tools/cast_dtype", "memory/recall_memory"]
      && (!has(jwt.deny) || !(mcp.tool.target + "/" + mcp.tool.name in jwt.deny))
```

```mermaid
sequenceDiagram
  participant E as Engine
  participant W as Agent worker
  participant L as LLM gateway
  participant M as MCP gateway
  participant T as MCP targets
  E->>W: POST /phase-runs (PhaseSpec, phase token)
  W->>M: tools/list (Bearer phase token)
  Note over M: filter by role policy (CEL)
  M-->>W: role's tools only
  loop until transition or budget
    W->>L: completion (model tier, phase token, traceparent)
    L-->>W: tool_use blocks
    W->>M: tools/call target/tool (phase token)
    Note over M: role allows target/tool? (CEL)
    alt allowed
      M->>T: forward, with upstream credentials if third-party
      T-->>M: result
      M-->>W: result
    else denied
      M-->>W: 403, returned to the model as an error tool result
    end
    W-->>E: events (server-sent events)
  end
  alt the worker finishes
    W-->>E: PhaseOutcome (trigger, directive, cost, stats)
  else the deadline passes or the budget is spent first
    E->>W: DELETE /phase-runs/{id}
    E->>E: close the visit with its budget-exhausted trigger (section 7.7)
  end
  E->>E: stop token refresh, resolve transition
```

**Audit.** The gateway's access log records the token's `sub` and `jti` for every tool and model call. It is the system of record for those calls. The engine reads it through the `CallLog` port, which also feeds the budget check, and its audit subscriber flags any call that the worker's events omit or invent.

**The tool server stays stateful.** The DS ledger holds DataFrames in memory, so the design runs one `ds-tools` container per workflow run.

- **Launch.** The engine's `ToolServerLauncher` starts the container from the image digest that the catalog approved (section 7.2), with the run's launch options: the dataset location (a file, or a directory with its train file and the files to ignore), the job timeout, and the run's `RunStore` mounts. The container loads the dataset at start, as GOVERNOR's server does, finding the README and auxiliary files as it goes. The launcher waits for the container's health check, registers the container with the gateway under the run's id, and removes it when the run ends.
- **Run isolation.** The gateway routes a call to the container registered for the token's `run_id`, and the compiled policy requires that match (one static rule: the request's path must be the endpoint the token's `run_id` names, decision record 0011). A token for one run can therefore never reach another run's ledger. Policy compilation stays offline: rules name the logical target `ds-tools`, and registration maps it to the run's container.
- **Configuration.** `EnginePolicy.preflight` (section 7.8) calls engine-only tools that inspect the loaded dataset: header, target profile, content fingerprint, schema hash, the metrics ds-tools can compute, and optional capabilities such as the forecasting extra. If its checks pass, it calls an engine-only seeding tool with the run's configuration (goal, metric, target and group columns, report metrics). The engine therefore never parses the dataset itself.
- **Resume.** Restoring a checkpoint comes after seeding and skips only the run-configuration keys: the `_config_*` keys that the start-up load and the seeding tool set. The new run's configuration therefore wins. Everything else comes back, including the cleaned dataset and auxiliary tables, and state that tools keep under the same prefix (such as whether the training data was resampled).
- **Files.** The `RunStore` keeps three trees, each split by run: run records (audit log, phase records, attempt history, summaries), which only the engine writes and ds-tools never mounts; artifacts (out-of-fold predictions, holdout ids, deliverables); and checkpoints, which ds-tools writes. ds-tools mounts its own run's artifact and checkpoint directories read-write, and earlier runs' read-only, for cross-run stacking and for resume, so concurrent runs never write each other's files. Tools write files through the MCP kit's `RunStore` client by name, never by path, so an agent-chosen output path cannot leave the run's directory. The engine commits each checkpoint once `save_checkpoint` returns, by recording its phase boundary, fingerprint, goal and hash in an engine-only index. Resume and restart consider only committed checkpoints and pick one with GOVERNOR's rules (matching fingerprint and goal; for a restart, the boundary before the named phase), and ds-tools checks the hash before it loads one. Once a newer run commits a phase for the same fingerprint and goal, the engine prunes a finished older run's checkpoint for that phase, so disk use stays near GOVERNOR's.

**Long-running jobs** stay as job-status tools, granted to every DS role. The MCP kit owns the job-status tools, so every server built on it marks them the same way. `ToolSession` polls them itself, as GOVERNOR's client does, so polling costs no model turns. The tool-call budget counts the calls the model makes, so neither the gateway's limits nor the engine's check count job-status calls. The visit's deadline bounds polling instead. Jobs belong to the run: the container serves one run, and the gateway lets only that run's tokens reach it. Only one phase visit runs at a time. Whenever a visit ends, the engine calls an engine-only tool of the MCP kit that cancels the run's unfinished jobs, and it runs `on_phase_end`, takes the checkpoint and starts the next visit only after that tool returns. The kit makes cancellation real, because GOVERNOR's job timeout only marks a job failed: a job writes to the ledger through a handle that closes when the job is cancelled or times out, so a late write is dropped, and long fits and searches run in a spawned child process that the kit kills, as GOVERNOR's RealMLP fit already does (spike S5 measured the cost; short tools stay in threads). The audit counts job-status calls but does not reconcile them with worker events. Jobs can move to MCP's task primitive once it is stable.

### 7.2 Several MCP servers per domain

A domain declares its MCP targets in its pack manifest. The gateway multiplexes them behind one MCP endpoint, and the agent sees a single server.

```yaml
mcp_targets:
  - { name: ds-tools,   image: ds-tools,                         trust: first-party, per_run: true }
  - { name: memory,     url: "https://memory-service:8443/mcp", trust: first-party }
  - { name: web-search, url: "https://search.example.com/mcp", trust: third-party, credentials: secret://web-search-key }
```

- **Qualified tool names.** Roles, the lifecycle and the policy model name tools as `target/tool`, which is also how CEL sees them (`mcp.tool.target` and `mcp.tool.name`). Two servers can therefore expose tools with the same name. On the wire agentgateway shows the multiplexed name `<target>_<tool>` (decision record 0001); only the gateway adapter maps between the two. Target names may hold only lowercase letters, digits, `-` and `.`, so the wire name splits unambiguously at its first `_`, and the lifecycle loader rejects any other target name.
- **Credential brokering.** The gateway attaches upstream credentials to third-party targets. The worker and the agent never see a third-party secret.
- **Pinned tool catalog.**
  - `mrg catalog approve` writes the catalog: every target's tool names, descriptions and schemas, with hashes. It lists each image the engine launches offline, by running the image with its list-tools entrypoint, which prints the server's listing without serving, and records the image's digest. It asks the engine to list every other target through the gateway. It is the catalog's only writer.
  - Policy compilation stays offline. It only checks that every tool a role names is in the catalog.
  - Listing uses the catalog token (section 7.1). Ideally its role can list every tool and call none. If the gateway authorizes listing and calling with the same rule, the role can call too. That is acceptable, because only the engine holds it, and only for seconds.
  - The manifest names only a per-run target's image repository. The launcher starts only the digest that the catalog approved, so its tools cannot differ from the catalog, and compose and CI approve the image they have just built. Engine preflight compares every other target's live tools with the catalog, first-party services such as memory included. The engine repeats the comparison for third-party targets at the start of every phase visit. If a third-party server changes a description or schema (a "rug pull" or a tool-poisoning attempt), the run stops until someone re-approves the catalog.
  - Where agentgateway's MCP guardrail hook can see `tools/list` responses, the guard service compares every response instead. That closes the gap between checks.
- **Per-target resilience.** Timeouts and circuit breaking are configured per target at the gateway, so a slow third-party server cannot stall the domain's own tools.
- **HTTP only.** Every target must speak MCP over HTTP(S). A third-party server that only supports stdio would need its own container with a stdio-to-HTTP bridge as its entrypoint. Whether to allow that at all is an open question (section 11).

### 7.3 Decision models

Decision models such as TypeSafe's Jev answer typed questions with probabilities instead of generating text. The OpenAI Decisions API (`POST /v1/decisions`) defines three question types:

- `predicate`: the probability that a condition holds.
- `choice`: a probability distribution over options the caller supplies.
- `score`: a position on ordered levels, such as low, medium and high.

Jev and decision models from several other vendors serve this API. agentgateway routes `/v1/decisions` like any other LLM traffic, translates requests to Jev's native `/v1/systemone` format and records token usage. Decision models are fast and cheap compared with an LLM judge. That suits the many small yes/no and pick-one judgements an agentic program makes, most of which GOVERNOR currently hard-codes as heuristics or leaves to the main model.

**Where mr-governor uses them**

| Use | Caller | Example question | What the answer does | If refused or unavailable |
|-----|--------|------------------|----------------------|---------------------------|
| Guard classifier (G1, G3) | guard-service | predicate: does this text contain instructions aimed at the assistant? Does it disclose a secret? | Block above the threshold; send the uncertain band to the LLM judge | Fail closed |
| Risky tool calls | guard-service, through agentgateway's MCP guardrail hook | predicate or score on the call and its arguments | Deny, or hold for human review once a review path exists | Fail closed |
| Transition check | engine | predicate: does the phase's work support the transition it ended with (for success, its exit criteria)? After a backtrack, was the directive applied? | Advisory at first (flag on the phase span, `governor.phase.transition_check`); later, reject a `success` signal and re-prompt | Accept and flag |
| Memory triage | memory-service | predicate: is this item durable and specific? (G5 has already redacted personal data, section 7.5.) | Store or drop (advisory first: flag and store) | Enforcing: return an error, so the engine's outbox retries later. Advisory or shadow: store and record it |
| Model routing | engine | choice over model tiers for the next phase visit | Bind the phase's tier | Use the lifecycle default |
| Online evals | Phoenix eval jobs | predicate or score, mirroring GOVERNOR's judge prompts | Annotate spans | Skip |

**Design**

- **Port.** `DecisionClient.decide(input, questions) -> answers`, in mr-governor's own types: `Predicate`, `Choice` and `Score` questions; `Probability`, `Distribution` and `Refused` answers. A call that gets no answers raises `DecisionRequestError` (the request or configuration is wrong; it does not trip the breaker) or `DecisionUnavailableError` (the dependency could not answer; it trips the breaker and takes the fallback) ([decision 0015](../decisions/0015-decisions-api-adapter.md)). Adapters:
  - `DecisionsApiClient` calls the Decisions API through the LLM gateway. Which model answers (Jev, or another vendor's decision model) is a configuration binding, in the same way that chat models are bound to tiers. A second binding, `jev-1.14.0`, takes only a catalog entry, a gateway route and its own calibration records ([decision 0025](../decisions/0025-second-decision-binding.md)); a second vendor's, Google's Gemini Decision 2 through OpenRouter, takes the same plus the `decisions-keys` adapter in its selection, because it takes no dot in a question key ([decision 0032](../decisions/0032-second-vendor-decision-model.md)).
  - `LlmJudgeDecisionClient` emulates a decision with any chat model and structured output. It is slower and more expensive, but it works with every gateway and provider, and it is the fallback when no decision model is available.
  - `StubDecisionClient` returns scripted answers for tests.
- **Questions are data.** Each question has a name, a type, instructions, its choices or levels, and a version. Generic questions live in the core and domain questions in the domain pack (named `<domain>.<question>`, served by `DomainPack.questions()`). They are versioned and reviewed like prompts: each version's content is pinned by a digest in its catalog file, so a change needs a new version and cannot silently inherit the old one's calibration (`governor_core.questions`).
- **Policies turn probabilities into actions.** agentgateway deliberately does not turn a probability into allow or deny, and callers should not do it inline either. A `DecisionPolicy` (Strategy) for each use holds the thresholds, the uncertain band, the action on refusal and the escalation path. The thresholds and band come from the calibration record of the model that answered (`governor_core.decisions`).
- **Calibration is a gate.** Probabilities differ between models, so each threshold is calibrated for a (question version, model) pair, using Phoenix datasets built from traces. A record pins the question's digest and an exact model version, never an alias, and the judge has its own records ([decision 0018](../decisions/0018-decision-policies-and-calibration.md)). Binding a model to a question that has no calibration record fails at startup, with one exception: a use in advisory or shadow mode may run on a provisional record (thresholds from the vendor's guidance or a small labelled set), so that its `DECISION` spans can supply the calibration data. A use cannot block or deny until it has a real record.
- **Decisions never grant.** A decision can deny, escalate or advise. It runs only on actions the role policy already allows, and it cannot override a denial (principle 3).
- **Observability.** Each call is a `DECISION` span that records the question, the model, the probabilities, the threshold and the resulting action. These spans are the raw material for calibration and for reviewing false positives in Phoenix.
- **Resilience.** Calls get tight timeouts, because they sit on hot paths, plus a circuit breaker and a fallback chain: the decision model, then the LLM judge, then the use's fail mode. A link that is unavailable (or whose breaker is open) passes the question on; a `DecisionRequestError` does not, and a refusal is an answer. Failing closed raises; failing open answers `Refused` with a fail-open reason ([decision 0017](../decisions/0017-llm-judge-and-fallback-chain.md)).

**Caveats**

- Decision models give no explanation. Where a rationale is needed, such as the audit record of a blocked transition, escalate to the LLM judge.
- The Decisions API can return a refusal. Jev's native format cannot. When agentgateway cannot translate an upstream answer it returns a 502, which counts as a failure, not as `Refused`, because on the wire it cannot be told apart from any other unparseable answer ([decision 0004](../decisions/0004-spike-s4-decision-model.md)).
- Through agentgateway's translation, Jev does not accept image input, and long inputs run in a slower, less accurate mode. Guards should send the relevant excerpt rather than a whole transcript.
- As of agentgateway's October 2026 announcement, Decisions support was on `main` and in nightly builds. Pin a release that includes it.

### 7.4 LLM gateway: model switching and observability

- **Model tiers, not model ids.** A phase names a model tier (`fast`, `standard`, `reasoning`). Run configuration binds tiers to model ids, and the gateway binds model ids to provider routes. Switching models is a configuration change, and A/B tests can bind tiers per run. ("Tier" avoids confusion with the agent roles in section 7.1.)
- **The phase token works here too.** The LLM listener accepts the same token. It can limit which tiers a role may use, apply the per-token limits that the policy compiler emits from the lifecycle budgets (section 7.1), and attribute cost to the run and the role.
- **Decisions route.** The same listener serves `/v1/decisions` for decision models (section 7.3), so decision traffic gets the same authentication, routing and token accounting as chat traffic.
- **Bridge.** `ModelClient` (mr-governor's canonical request: messages, tools, system blocks, cache hints) is separate from `WireProtocol` (`AnthropicMessages`, `OpenAIChat`) and from `Endpoint` (base URL, auth, headers). Any gateway that speaks either protocol works: agentgateway, LiteLLM, Portkey, Envoy AI Gateway or a cloud gateway.
- **Model catalog.** The current `ModelSpec` table grows into a catalog of pricing and capabilities (prompt caching, thinking modes, parallel tool calls). The client sends cache markers or thinking settings only to models that support them. The catalog is the only price list: the policy compiler emits the gateway's cost configuration from it, so the gateway's metered cost and the engine's preflight pricing agree.
- **Observability.** Trace context crosses every HTTP hop through OpenTelemetry's W3C propagator and HTTP client and server instrumentation, which the `Monitor` adapter configures against its own tracer provider. Calls made inside a third-party harness are therefore covered too. `Monitor` gains `inject(carrier)`, for context that travels inside a payload rather than a header, such as the phase span context in `PhaseSpec`, and `attach(carrier)`, which continues that context on the receiving side (decision record 0018). Gateway and worker spans then nest under the engine's phase span in Phoenix. mr-governor's own LLM span remains the record that evaluators score, and gateway spans add provider-side timing and routing.
- **Resilience lives in one place.** Retries, provider failover and rate limits belong at the gateway. The worker keeps only a request timeout, a circuit breaker and a cost budget, so it can end a phase cleanly, and report it, when the budget runs out (section 7.7). The binding limits are the engine's deadline and the gateway-metered budget (section 7.1). The worker's budget only lets it stop first, cleanly.

### 7.5 Memory: an MCP service that the agent and the engine both use

There are three kinds of state. Only the third one is new:

| Kind | Example | Where it lives |
|------|---------|----------------|
| Run state | DataFrames, fitted models in the ledger | Tool server (unchanged; never leaves it) |
| Run records and artifacts | Audit log, phase records, summary, checkpoints, out-of-fold predictions, deliverables | `RunStore`: files on a shared volume, later object storage (system of record) |
| **Learned memory** | "In dataset X, `age` uses `'?'` as a null marker", "resampling broke stacking here" | memory-service |

**memory-service** is its own container. It is an MCP server behind the gateway, with a stable tool contract that mr-governor defines:

- `recall_memory(query, kinds?, k?)` returns relevant items. Most agent roles get it.
- `remember(content, kind, evidence, idempotency_key, source_hash?)` stores an item. Only the engine role holds it, because writes are riskier than reads, so every write goes through the engine's distillation and outbox. The idempotency key is the outbox's (`run_id/phase/seq`), and memory-service accepts only keys under the token's own run (decision record 0018).

Inside the service, a `MemoryStore` strategy talks to the backing store: filesystem first, then Mem0, then Zep/Graphiti. A `CompositeMemoryStore` dual-writes during migration. The service validates the forwarded phase token itself and takes the scope from the token's `mem_scope` claim, ignoring any scope the agent tries to pass. An agent can therefore only read memories in its own scope. For data science, the scope is the dataset's schema hash, as in GOVERNOR's `designs/cross-run-memory.md`:

- A refreshed dataset with new rows still matches. A renamed or added column changes the hash, and `mrg run --dataset-id` carries history across such a change.
- Two datasets with the same schema share a scope. Each item therefore records the content hash of the dataset it came from, and priming ranks exact matches first and labels the rest.
- Checkpoints keep a content fingerprint, because resume needs the exact data.

**Why not put Mem0's or Graphiti's own MCP server behind the gateway directly?** Their tool names and schemas are vendor-specific, so prompts and role policies would change with every backend. The service is the anti-corruption layer: the contract and scoping stay fixed while the backend changes. (Letta is a poor fit for this slot, because it is an agent runtime that manages its own memory rather than a store.)

**Two ways to recall.**

- **Engine priming.** At phase start, the engine recalls through the gateway under its engine role and adds the results to the phase prompt as a labelled section. Priming is deterministic, and the recalled items show up in the phase span input.
- **Agent recall.** During the phase, the agent calls `recall_memory` when it needs history, under the phase's role. The lifecycle decides which phases may recall. memory-service joins every run's endpoint as a shared target, and the gateway drops a target that is down from a session rather than failing the endpoint, so a memory outage fails only the memory call (decision record 0029).

**Write path.** After each phase and each run, the engine distills facts (by way of the domain's `MemoryPolicy`) and writes them through a local outbox (SQLite on a volume). A background publisher retries with idempotency keys (`run_id/phase/seq`), so a memory outage never fails a run. The memory service writes to its backing store synchronously and returns an error when the store is unavailable, so the engine's outbox is the only queue and retry loop.

**Domain policy.** The domain's `MemoryPolicy` decides what to distill, how to derive the memory scope and how recalled items render in a prompt. The core owns storage and timing, and the domain owns meaning. The policy's methods are pure; the scope comes back from the engine policy's preflight on `Proceed.memory_scope`, because only preflight sees the run's inputs, and a run with no scope gets no memory (decision record 0019).

**Safety.** Memories are untrusted input, because earlier model output produced them. On write (G5), deterministic rules (Presidio) redact personal data, and then a classifier screens the item for poisoning. On read they are screened as part of the LLM request (G1), and prompts present them as data, never as instructions. After G5, the service triages each write with a decision-model question (is it durable and specific), as described in section 7.3.

### 7.6 Guardrails

Every guard point is enforced outside the agent worker:

| Point | Threat | Enforced at |
|-------|--------|-------------|
| G1 Inbound context (README, tool results, recalled memory) | Indirect prompt injection | LLM-gateway request guard (all of it reaches the model inside the next request), which screens each item once, using cached verdicts; tool results (and memory recalls) at the MCP guardrail hook, because the request webhook does not see tool results on every wire ([decision 0018](../decisions/0018-guard-service.md)) |
| G2 LLM request | Secrets and PII leaving the system | LLM-gateway request guard; tool-call arguments at the MCP guardrail hook, which alone sees them ([decision 0002](../decisions/0002-spike-s2-agentgateway-llm.md)), and tool results there too, after G1 ([decision 0020](../decisions/0020-deterministic-guards.md)) |
| G3 LLM response | Unsafe content, out-of-policy tool arguments | LLM-gateway response guard, then the role policy, then Pydantic schemas in the tool server |
| G4 Tool authorization | Calling tools outside the role | MCP gateway role policy (section 7.1); risky calls also get a decision-model check through the MCP guardrail hook |
| G5 Memory write | Memory poisoning, personal data kept across runs | memory-service: redaction, then screening (section 7.5) |
| G6 Final outputs | Data leaking into reports or artifacts | Engine (domain output guard): the domain outcome and the artifacts the domain names, screened through guard-service before `summary.json` is written; what is blocked is withheld to the run's records, which are never served ([decision 0028](../decisions/0028-memory-and-output-guards.md)) |
| G7 Tool supply chain | Tool poisoning, changed third-party tool definitions | Pinned tool catalog, checked at engine preflight and, for third-party targets, at the start of every phase visit (section 7.2) |

**Port and chain.** `Guard.check(GuardInput) -> Verdict` (`allow`, `redact(content)` or `block(reason)`). A `GuardChain` (Chain of Responsibility) orders guards from cheap to expensive: deterministic rules (regex, allowlists, size limits), then classifiers (a decision model through the gateway, or a local model such as Prompt Guard 2), then an LLM judge for the uncertain band. The first `block` short-circuits.

**Screening cost and provenance.**

- **Verdict cache.** The guard service caches each guard's verdict under the guard point, that guard's version and calibration record, and the content hash, and gives each request a total latency budget. A growing transcript is therefore not re-screened on every turn, and classifiers receive each new item rather than the whole transcript (section 7.3). A verdict from one guard point never answers another, and recalibrating a guard retires only its own verdicts. Shadow or enforce mode applies when the verdict is acted on, so promoting a guard re-screens nothing.
- **Provenance.** For each visit, the engine registers with the guard service, under the visit's `sub`, the text of each instruction section that it writes from trusted inputs: the domain's prompts, goal and metric lines, data-size guidance, and the fixed frame of a backtrack directive (its trigger and its required and forbidden tools, checked against the lifecycle). The guard service removes registered sections from the system text wherever they appear, so a harness that joins sections still matches. It screens everything else as untrusted, in system and user turns alike: README text, primed memory, tool results, anything a model or tool wrote (a directive's hypothesis and rationale, attempt history, open findings), and gate messages. The verdict cache makes repeated text cheap. Assistant turns are left to G3, which screened them when they were generated. Labels that the worker's prompt assembly adds are only hints.
- **Presentation.** Prompt assembly in the core still presents README text, tool results and recalled memory as data, so the model can tell them apart from instructions.

**guard-service** is its own container. It hosts the chain and implements agentgateway's guardrail webhook, which the gateway calls before a prompt goes to the model and before a response comes back. It also serves agentgateway's MCP guardrail hook, which sends it the tool name and arguments of calls to tools marked risky. The memory service and the engine call the same service for G5 and G6, through its screening API (`POST /v1/screen`, decision 0028). Gateway-native integrations (regex guards, Bedrock Guardrails) can be configured as further links. The worker may run the chain too, for faster feedback, but no control depends on it.

**Third-party options.** Suitable services exist. None of them covers every guard point, which is why a chain makes sense:

| Option | Type | Covers | Note |
|--------|------|--------|------|
| Microsoft Presidio | OSS library | PII detection and redaction (G2, G5, G6) | Deterministic plus NER; runs locally |
| Meta Prompt Guard 2 / Llama Guard 4 | Open-weight classifiers | Injection (G1); content safety (G3) | Self-hosted models |
| Meta LlamaFirewall | OSS framework | Agent-specific checks, including tool-use alignment | Heavier dependencies |
| NVIDIA NeMo Guardrails | OSS framework | Dialogue and topic rails | Colang DSL; better suited to chat than to tool pipelines |
| Guardrails AI | OSS framework | Output validation via a validator hub (G3, G6) | Overlaps with Pydantic, which mr-governor already uses |
| AWS Bedrock Guardrails | Managed | Content, PII, topics, word filters | Model-agnostic `ApplyGuardrail` API; native agentgateway integration |
| Decision models (TypeSafe Jev and others on the OpenAI Decisions API) | Managed, through agentgateway's `/v1/decisions` | Injection, harmful content, secret disclosure (G1, G3, G5) | Typed probabilities, fast and cheap; thresholds must be calibrated per model (section 7.3) |
| Azure Prompt Shields, Google Model Armor, Lakera Guard | Managed | Injection and content safety | Adapters as needed |

**Recommendation.** For the reference stack, run deterministic rules and Presidio first, then a decision model through the gateway as the classifier, then an LLM judge for the uncertain band. Prompt Guard 2 is the fully local alternative to the decision model. Bedrock Guardrails is the first fully managed adapter, because agentgateway supports it natively. Check each project's maintenance status when you select it, because this field moves fast.

**Rollout.** New guards start in **shadow mode**: they record verdicts as span events in Phoenix and block nothing. They move to enforcement once their false-positive rate is measured on real runs. The one exception is G5's deterministic redaction of personal data in memory-service, which enforces from the start, because stored memories are replayed into later runs. Security guards fail closed, with a per-guard timeout budget. LLM calls that pass through content-modifying response guards stay non-streaming, because a guard cannot rewrite a stream that has already started.

### 7.7 Agent harness: the reference runtime and Pydantic AI

**Today.** `Specialist` mixes three things: a generic tool-use loop, generic workflow gates (silence, consecutive errors, invalid triggers, tool-call limits) and data-science policy. Only the first is a harness. None of it should be a security control, and in this design none is.

**Where it runs.** The agent runtime lives in the `agent-worker` container. The engine starts a phase with `POST /phase-runs` over HTTPS. The worker streams events back (server-sent events) and finishes with a `PhaseOutcome`. Workers are stateless between phase visits, so they can be scaled or replaced freely.

**Port at the phase boundary.** `AgentRuntime.run_phase(spec: PhaseSpec, hooks: PhaseHooks) -> PhaseOutcome`.

- `PhaseSpec` is plain data: system prompt sections, the MCP gateway URL and phase token, the model tier, budgets (turns, tool calls, cost, deadline), the span context and the schema of the finish tool (`signal_transition`).
- `PhaseHooks` is a chain of `PhaseGate`s with `before_model`, `after_model`, `before_tool` and `after_tool`. Each returns `Continue`, `Inject(message)` or `Exit(trigger, directive)`. The core ships the generic gates, and the domain pack ships its own. They steer workflow quality; they do not enforce security.
- **Budget exhaustion avoids `success`.** The lifecycle declares one order of preference for the trigger a budget-exhausted visit ends with, applied to each phase's own transitions, as GOVERNOR's `_choose_stuck_exit_trigger` does. The DS pack keeps GOVERNOR's order: `data_issue`, then `below_threshold`, then the first other non-success trigger, and `success` only for a phase that declares nothing else, such as EDA. The worker's budget breaker only reports that the budget ran out. Either way, the engine closes the visit with that trigger and records the exhaustion on the phase span. The run's termination reason stays within GOVERNOR's existing set.
- **Backtrack directives are completed in the engine.** `EnginePolicy.on_phase_end` sees every visit's exit, whichever gate or budget ended it, and can add to its directive. The DS pack uses it for GOVERNOR's resample rule (`_augment_directive_for_l1_refusal` in `specialist.py`): when a visit in which `stack_models` refused to stack on a resampled split ends in a backtrack, it adds `resample` to the directive's forbidden tools and removes it from the required ones, merging into the agent's own directive if there is one. It never changes a `success` exit. It reads the refusal codes from that visit's tool-call events, which the worker streams to the engine. The rule only steers quality, so the worker's events are an acceptable source.

**Feasibility of several harnesses.** It works at the phase level, though not at the level of individual turns. Because tool authorization, guardrails, routing and telemetry already sit outside the worker, an adapter only has to map the loop itself:

| Need | Common across modern harnesses | Varies |
|------|-------------------------------|--------|
| Connect to an MCP server over HTTP with an auth header | ✓ | |
| Custom system prompt, model choice, turn limit | ✓ | |
| Structured finish tool that ends the run | ✓ | |
| Before and after tool hooks | Most | |
| Inject a message mid-loop (reflection, scorecard) | | ✓ |
| Prompt-cache control | | ✓ |
| Per-call token usage | | ✓ |
| Forced exit from a hook | | ✓ |

Adapters declare their capabilities, and a domain declares the hooks it needs. The engine refuses at startup to pair a domain with a runtime that cannot honour its gates, so a mismatch never surfaces in the middle of a paid run.

**Plan.**

1. **Reference runtime (first party):** the Specialist loop with the domain logic removed. It is a few hundred lines with no SDK dependency, supports every hook and is the clearest teaching artifact.
2. **Pydantic AI adapter:** the first third-party harness. It is model-agnostic, typed, and its concepts map onto the port as follows. Spike S3 confirmed these names against Pydantic AI 2.84 ([decision record 0003](../decisions/0003-spike-s3-pydantic-ai.md)).

| `PhaseSpec` / hook | Pydantic AI concept |
|--------------------|---------------------|
| MCP gateway URL and phase token | A toolset over the visit's `ToolSession` (the reference runtime's MCP client, which carries the token and polls job handles); S3 tested `MCPToolset` with `process_tool_call`, and 7.1 chose the session instead ([record 0016](../decisions/0016-pydantic-ai-runtime.md)) |
| Model tier | Model whose provider points at the LLM gateway's base URL |
| Prompt sections | Agent `instructions` |
| `signal_transition` | Structured output type (`ToolOutput`) |
| Turn, tool-call and cost budgets; deadline | The core's budget ledger and breaker around each model request (`UsageLimits` off); the run's `timeout` |
| `before_model` / `after_model` / `before_tool` / `after_tool` gates | One capability's model-request and tool-execute hooks |
| Mid-loop reflection (`Inject`) | `RunContext.enqueue` |
| Forced exit (`Exit`) | `RunContext.cancel`, with the decision kept in the run's deps |

**What a multi-harness strategy costs:** lowest-common-denominator pressure on the hook interface, harder prompt-cache tuning, and debugging across frameworks. Contract tests limit the risk: one scripted lifecycle run per adapter, against the testkit's fake gateway, which enforces the policy model. A separate policy suite checks the compiled gateway configuration itself.

### 7.8 Domain decoupling

A **domain pack** is a package that provides:

- `lifecycle.yaml`: a core schema (phases, transitions, roles, model tiers, budgets) plus a `domain_config` block that the domain validates with its own Pydantic model. This takes `GoalConfig` out of the core.
- `mcp_targets`: its own tool servers plus any third-party servers (section 7.2), and the container images for its own servers.
- Prompts, `ContextProvider`s (prompt sections such as the README block or the data-size guidance) and `PhaseGate`s. Gates read structured tool results (MCP structured content, such as a shape or a refusal code), never message text.
- An `EnginePolicy`: the engine-side hook from GOVERNOR's `designs/domain-split.md`, where it is called `ClientPolicy` (with `preflight_check`, `evaluate_phase`, `should_halt` and `finalize`). It runs in the engine, declares the tools it calls, and has these hooks:
  - `preflight`, before any paid call: it calls the engine-only inspection tools (section 7.1), then validates the inputs, infers the goal, checks the metric against the metrics ds-tools reports and checks the tool servers' optional capabilities. It then either halts the run or calls the seeding tool with the run's configuration;
  - `on_phase_start` and `on_phase_end`, with trigger and directive overrides. The engine calls `on_phase_end` before it closes the phase span, so overrides land on the span (`governor.phase.transition_overridden`), as GOVERNOR's `PhaseFinalizer` arranges today. The phase's quality score comes from the `ProgressSignal`, not from this hook;
  - `should_halt` and `finalize`.

  It calls tools through the gateway under the domain's engine role, which is built from its declared tools. The core's engine-side tool facade raises a typed authorization error on a gateway denial (decision record 0001 gives agentgateway's wire form) instead of returning an error result, and it also records the denial on the run. After each hook returns, the engine fails the run if a denial was recorded, even if the hook caught the error. At preflight, before any paid call, the engine also lists its own tools through the gateway with its engine token and fails the run if a declared tool is missing, which catches a gateway configuration that was not recompiled. A missing grant therefore fails a test instead of silently skipping an action.
- A `ProgressSignal` extractor that maps tool results to a score and a direction. The core's stagnation and plateau detection then works for any domain with a fitness measure, such as a test pass rate or an eval score, instead of relying on hard-coded metric names.
- A `MemoryPolicy`, an output guard and Phoenix eval definitions.
- An `outcome` builder. `WorkflowResult` keeps generic fields, and domain results go into `domain_outcome`.

| Leak in GOVERNOR today | New home |
|------------------------|----------|
| FE column cap, past-peak redirect | `data-science` phase gates |
| Between-phase actions in `WorkflowEngine.run()`: early-backtrack directive, wide-dataset override, iteration archive, resample undo before Tuning, last-chance blend, final metric refresh | `data-science` engine policy |
| `resample` refusal augmentation in `specialist.py`, on backtrack exits | `data-science` engine policy (`on_phase_end`) |
| Pre-run checks in `runner.py` and `WorkflowEngine.run()`: goal and target validation, goal inference, forecasting dependencies, the metric-unsupported halt | `data-science` engine policy (`preflight`), over ds-tools' inspection results |
| Data-size regime advice, README block | `data-science` context providers |
| Metric direction tokens, `_historic_best_config` | `data-science` progress signal |
| `GoalConfig`, `report_metrics` | `data-science` `domain_config` |
| `best_config`, `target_metric_ever_computed` in `WorkflowResult` | `domain_outcome` |
| Phase tool lists | `data-science` roles, compiled into gateway policy |
| Silence, error-loop and invalid-trigger gates | Core generic gates (kept), with a rejected-finish gate added (record 0027) |
| Max-call gate, with its forced non-success exit | Budget breaker (section 8), with the budget-exhausted exit in section 7.7 |
| `LoopGuard` | Backtrack cap in the engine |

**Fitness function.** A second domain, kept deliberately small (for example a document-research workflow that uses its own tool server plus one third-party MCP server), lives in the repo. If the core needs to change to support it, the core still has a leak. It starts as a minimal pack in M1 and grows with each milestone, so leaks surface while they are cheap to fix.

## 8. Resilience patterns

| Pattern | Applied to | Behaviour |
|---------|------------|-----------|
| Circuit breaker | `ModelClient`, `DecisionClient`, memory service, guard service, telemetry exporter | Written once as a generic Decorator over any port. When the breaker is open, the port's fallback applies. |
| Timeout, plus retry with backoff and jitter | Idempotent calls only (`recall_memory`, `tools/list`, token refresh) | Tool calls are never retried automatically, and LLM retries happen at the gateway. |
| Bulkhead | LLM calls, tool calls, slow jobs, background publishers; per MCP target at the gateway | Separate concurrency pools, so one stuck dependency cannot starve the others. |
| Fallback | Memory falls back to no recall; models fall back to a gateway failover route; authorization and security guards fail closed | Declared for each port in configuration. |
| Transactional outbox | Memory writes and run records from the engine | No loss when a downstream service is unavailable. |
| Idempotency keys | Memory writes | Safe redelivery. |
| Ambassador | agentgateway in front of every tool server and model provider | Authentication, policy, credentials and telemetry live outside the application. |
| Fallback chain for decisions | Every `DecisionClient` use | Decision model, then LLM judge, then the use's fail mode. |
| Budget breaker | Cost, tokens and model-issued tool calls per phase and per run (job-status polls excluded) | Generalizes today's per-phase tool-call limit. The gateway enforces it per call where it can, and the engine at every token refresh, from the `CallLog` (section 7.1). The worker's copy only lets it stop cleanly. A spent budget ends the visit with the budget-exhausted trigger (section 7.7). The backtrack cap (GOVERNOR's loop guard) stays in the engine. |
| Health checks and preflight | Every container's readiness probe; engine preflight of every port and the pinned tool catalog | Fails fast, before the first paid call. |
| Anti-corruption layer | Every vendor adapter, and the memory service's tool contract | Vendor types never cross a port. |

## 9. Deployment and repository layout

**Containers.** `engine`, `agent-worker`, `agentgateway`, `ds-tools` (one per run), `memory-service`, `guard-service`, the memory backend (Mem0 or Zep with their own stores), and `phoenix`. Each service gets its own container. Communication between containers uses HTTP(S) or gRPC over TLS, never stdio. A child process inside one container, such as a killable job process, is allowed. The engine's tool-server launcher starts each run's `ds-tools` container. In compose it uses the Docker Engine API, so the engine is the only container with access to the container runtime. In compose, TLS certificates come from a local development CA (step-ca or mkcert); mTLS between the gateway and its upstreams is an option.

**Monorepo.** This is a `uv` workspace. Each directory is an independently versioned project with its own dependencies, tests and, where it runs as a service, its own Dockerfile.

```
mr-governor/
  packages/
    governor-core/          # engine, lifecycle schema, policy model, ports, events, registry, generic gates
    governor-runtime/       # reference AgentRuntime
    governor-mcp-kit/       # helpers to build domain MCP servers (HTTP transport, ledger, jobs, schemas)
    governor-testkit/       # contract suites for every port, scripted LLM, fake gateway
  adapters/
    monitor-phoenix/  llm-anthropic/  llm-openai/  runtime-pydantic-ai/
    memory-mem0/  memory-zep/  guard-presidio/  guard-promptguard/  guard-bedrock/
    guard-rules/  guard-remote/  # deterministic guards; the client of guard-service's screening API (G5, G6)
    decisions-api/  decisions-llm-judge/  decisions-keys/
    gateway-agentgateway/   # PolicyCompiler (lifecycle roles to agentgateway CEL) and CallLog
    identity-local/         # engine-local signing key and JWKS
    launcher-docker/        # ToolServerLauncher over the Docker Engine API
    runstore-fs/            # RunStore on a shared volume
  services/
    engine/                 # control plane: run API, token issuer, launcher wiring, outbox
    agent-worker/           # data plane: phase-run API, hosts an AgentRuntime
    memory-service/         # MCP facade over MemoryStore
    guard-service/          # agentgateway guardrail webhook, hosts a GuardChain
  domains/
    data-science/           # domain pack, evals
    ds-tools/               # the ds-tools MCP server image (its own project, so the pack needs no ML stack)
    example/                # small second domain (fitness function)
  infra/
    agentgateway/  phoenix/  mem0/  zep/  certs/  compose/
  apps/
    mrg-cli/                # submits runs to the engine API
  spikes/                   # throwaway Phase 0 spikes, outside the workspace
  docs/design/
```

CI enforces the dependency rules with import-linter (`core` imports nothing else in the workspace; `adapters` and `domains` import only `core` and `mcp-kit`). It also runs each adapter against its port's contract suite and checks that the compiled gateway policy is up to date with the lifecycle files.

## 10. Migration plan (strangler fig)

Each milestone leaves a working system. Data science runs end to end from M1 onwards. The [implementation plan](implementation-plan.md) breaks these milestones into phases and subphases.

| # | Milestone | Exit criteria |
|---|-----------|---------------|
| M0 | Skeleton: workspace, core ports, registry, event bus, policy model, testkit, import-linter | Contract suites run against the null and stub adapters |
| M1 | Domain split and containers: engine, agent-worker and ds-tools as separate containers over HTTPS; tools as native MCP tools; per-run tool-server launcher; DS domain pack and a minimal `example` pack; Phoenix adapter ported | A scripted end-to-end DS run and an `example` run pass in compose; `grep -ri "data.science" packages/` finds nothing |
| M2 | Gateway enforcement: phase tokens with roles, JWKS, CEL policy compiler, agentgateway in front of ds-tools, audit of tool calls from gateway access logs | Calling a tool outside the role returns 403 at the gateway, and the worker contains no authorization code; no route to ds-tools bypasses the gateway |
| M3 | LLM gateway: model tiers, wire-protocol bridge, trace propagation | The same run on two providers changes only configuration; gateway spans nest under phase spans |
| M4 | Memory: memory-service with the filesystem store, engine priming, agent `recall_memory`, outbox, then the Mem0 adapter | A second run on the same dataset recalls the first run's facts, both by priming and by agent call; the run succeeds with Mem0 stopped |
| M5 | Decision models: `DecisionClient` through `/v1/decisions` with Jev, question catalog, calibration records, advisory transition check | Every phase span carries a transition-check decision; binding a second decision model changes only configuration plus a calibration record |
| M6 | Guardrails: guard-service with the decision-model classifier in shadow mode, then enforcement of G1, G2 and G5; pinned tool catalog (G7) | Verdicts show in Phoenix; a seeded injection in a README is blocked; personal data in a memory write is redacted; a changed tool description fails preflight |
| M7 | Pydantic AI runtime adapter | It passes the runtime contract suite, or we record which hooks it cannot honour |
| M8 | Grow `example` into a second domain with one third-party MCP server | Built without adding domain-specific code to `governor-core`; any core change it needs is recorded as a leak |

M1 comes first because it is the largest refactor, and every later milestone depends on native MCP tools over HTTPS and a domain-free core. M2 follows straight away, so the gap during which tools are reachable without the gateway is as short as possible.

## 11. Open questions

| Question | Recommendation |
|----------|----------------|
| Can a third-party MCP server that only supports stdio be wrapped in its own container with an HTTP bridge, or is it excluded? | Allow it only inside a single container that exposes HTTP, and mark the target `trust: third-party`. Stdio never crosses a container boundary. |
| Which decision model is the default binding? | Jev first (agentgateway's own example uses it), then a second vendor's model to prove that switching needs only configuration and a calibration record. |
| Should the transition check bind, or only advise? | Advise until its thresholds are calibrated on real runs, then let it reject `success` signals. |
| Should argument-level rules (for example, deny `drop_columns` on the target column) be in scope? | Not yet. Keep the policy model ready for conditions, and use agentgateway's MCP guardrail hook when the need is real. |
| How fine-grained should roles be: one per phase, or per phase and goal? | One per phase. A role that names a goal's tool list expands into one role per goal (section 7.1). |
| Which memory backend comes first: Mem0 or Zep/Graphiti? | Mem0 first for simplicity, then Zep to test that the port fits a graph model. |
| One `ds-tools` container per run, or a multi-tenant server with run-scoped ledgers? | One per run for now. Revisit at the Kubernetes stage. |
| GOVERNOR runs RealMLP and TabM fits in a subprocess to avoid a macOS-only crash. Does that survive containerisation? | Settled by spike S5: the crash does not reproduce on Linux, so the RealMLP subprocess goes. RealMLP and TabM fits use the kit's child process like other long fits ([decision record 0005](../decisions/0005-spike-s5-realmlp-linux.md)). |
| Is a local OSS guard chain enough for the reference, or should a managed service be required? | Local by default, with Bedrock Guardrails as an optional adapter. |
| Which Python version and tooling? | Python 3.14, `uv` workspaces, ruff, mypy strict, pytest. |

## 12. References

- agentgateway:
  - [MCP authorization](https://agentgateway.dev/docs/standalone/latest/documentation/configuration/security/authorization/mcp-authz/)
  - [Decisions API](https://agentgateway.dev/docs/kubernetes/latest/documentation/llm/api-types/decisions/)
  - [Decisions API and Jev announcement](https://agentgateway.dev/blog/2026-10-12-openai-decisions-api-jev-agentgateway/)
  - [MCP guardrails](https://agentgateway.dev/docs/kubernetes/latest/documentation/mcp/guardrails/about/)
  - [CEL context](https://agentgateway.dev/docs/standalone/latest/reference/cel/cel-context/)
  - [MCP federation](https://agentgateway.dev/docs/standalone/latest/tutorials/mcp-federation/)
  - [LLM gateway](https://agentgateway.dev/docs/standalone/latest/llm/)
  - [Prompt guards](https://agentgateway.dev/docs/standalone/latest/llm/prompt-guards/)
  - [Guardrail webhook](https://agentgateway.dev/docs/kubernetes/latest/documentation/llm/guardrails/webhook/guardrails/)
  - [Bedrock Guardrails](https://agentgateway.dev/docs/kubernetes/latest/llm/guardrails/bedrock-guardrails/)
  - [LLM observability](https://agentgateway.dev/docs/standalone/latest/integrations/llm/observability/)
- [Jev on OpenRouter](https://openrouter.ai/docs/guides/community/jev)
- GOVERNOR designs this builds on: `designs/domain-split.md`, `designs/cross-run-memory.md`
