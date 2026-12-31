# Codebase tour

This guide explains how the repository is laid out: what each directory holds, how the parts depend on each other, and where to look when you want to change something. It describes the code as of 2026-12-30. For the reasons behind the design, read the [reference architecture](../design/reference-architecture.md). For the rules you follow when changing code, read [contributing](../contributing.md).

## The big picture

mr-governor is a [uv](https://docs.astral.sh/uv/) workspace: one repository holding about 30 Python projects, each with its own `pyproject.toml`, version, dependencies and tests. They fall into layers, and the arrows below are the only imports allowed. CI checks them with [import-linter](https://import-linter.readthedocs.io).

```mermaid
flowchart TB
  SVC["services/*<br/>engine, agent-worker,<br/>memory-service, guard-service"]
  APP["apps/mrg-cli"]
  ADP["adapters/*<br/>one vendor or technology each"]
  DOM["domains/*<br/>domain packs and their tool servers"]
  KIT["packages/governor-mcp-kit<br/>building blocks for tool servers"]
  RT["packages/governor-runtime<br/>the reference agent loop"]
  CORE["packages/governor-core<br/>engine, lifecycle, ports, events"]
  SVC --> ADP & DOM & RT & CORE
  APP --> ADP & DOM & CORE
  ADP --> CORE
  DOM --> KIT --> CORE
  DOM --> CORE
  RT --> KIT & CORE
```

Four ideas explain most of the layout:

- **The core defines ports; adapters implement them.** A port is a small `typing.Protocol` in `governor_core.ports`, such as `ModelClient`, `MemoryStore` or `Guard`. Each adapter implements one port for one vendor and lives in its own project under `adapters/`. Vendor types never leave the adapter.
- **Adapters are found by name.** Each adapter registers a Python entry point, such as `governor.memory: mem0`. Configuration names the adapter, and the core's `Registry` loads it on first use, so an adapter's SDK is only needed when something selects it.
- **Only a service's entry point picks adapters.** Each container has one composition root (`wiring.py` in each service), which reads settings and builds the concrete adapters. No other module chooses an implementation.
- **The core knows no domain.** Phases, tools, metrics and datasets are data a domain pack declares. A test (`packages/governor-core/tests/unit/test_domain_free.py`) reads every domain's lifecycle and fails if a domain's names appear in shared code.

Each process runs in its own container, and every hop between containers is HTTPS through [agentgateway](https://agentgateway.dev). The [compose stack](../../infra/compose/README.md) starts them all.

## Directory by directory

### `packages/`: the shared libraries

| Project | What it holds | You'd change it to |
|---|---|---|
| [`governor-core`](../../packages/governor-core/) | The workflow engine (`engine/`), the lifecycle schema and loader (`lifecycle/`), the ports (`ports/`), the policy model that roles compile from (`policy/`), events, budgets, gates, the guard chain, the decision-question catalog, the model catalog and its prices (`model_catalog/`), and the registry. It imports no other workspace project and no vendor SDK. | Change how every run behaves, add a port, or add a model to the price list |
| [`governor-runtime`](../../packages/governor-runtime/) | The reference `AgentRuntime`: the tool-use loop that runs one phase visit, its MCP session to the gateway, and token refresh. | Change the built-in agent loop |
| [`governor-mcp-kit`](../../packages/governor-mcp-kit/) | Building blocks for a domain's MCP tool server: the HTTPS transport, the per-run state ledger, slow tools as killable jobs, the visit fence, input sanitizing and the health probe. | Change what every domain tool server gets for free |
| [`governor-testkit`](../../packages/governor-testkit/) | Test support only: a contract suite per port (`contracts/`), a scripted model, a mock model provider, a fake gateway and in-memory stores. No production code imports it. | Add a contract test, or a fake for a new port |

### `adapters/`: one technology each

Each adapter implements one port and passes that port's contract suite from the testkit.

| Port | Adapters |
|---|---|
| Agent runtime | [`runtime-pydantic-ai`](../../adapters/runtime-pydantic-ai/) (the reference runtime lives in `packages/governor-runtime`) |
| Model client | [`llm-anthropic`](../../adapters/llm-anthropic/) (Messages API), [`llm-openai`](../../adapters/llm-openai/) (Chat Completions, also for OpenRouter and other compatible providers). Neither holds a provider key: the gateway adds it. |
| Decision client | [`decisions-api`](../../adapters/decisions-api/) (the Decisions API, for Jev and others), [`decisions-llm-judge`](../../adapters/decisions-llm-judge/) (any chat model as the fallback), [`decisions-keys`](../../adapters/decisions-keys/) (a decorator for vendors with narrow question keys), [`guard-promptguard`](../../adapters/guard-promptguard/) (a local injection classifier) |
| Guard | [`guard-rules`](../../adapters/guard-rules/) (deterministic regex and size checks), [`guard-presidio`](../../adapters/guard-presidio/) (personal-data redaction), [`guard-remote`](../../adapters/guard-remote/) (asks guard-service) |
| Memory store | [`memory-fs`](../../adapters/memory-fs/) (JSON lines), [`memory-mem0`](../../adapters/memory-mem0/) (Mem0) |
| Gateway | [`gateway-agentgateway`](../../adapters/gateway-agentgateway/): compiles lifecycle roles into agentgateway policy, and reads the gateway's access log as the call log |
| Identity | [`identity-local`](../../adapters/identity-local/): the engine's signing key, phase tokens and JWKS |
| Tool-server launcher | [`launcher-docker`](../../adapters/launcher-docker/): starts each run's tool-server containers through the Docker Engine API |
| Run store | [`runstore-fs`](../../adapters/runstore-fs/): run records, artifacts and checkpoints on a shared volume |
| Monitor | [`monitor-phoenix`](../../adapters/monitor-phoenix/): spans to Phoenix over OTLP |

### `services/`: the containers you deploy

| Service | Role | Trust |
|---|---|---|
| [`engine`](../../services/engine/) | The control plane. It serves the run API that `mrg` talks to, runs the workflow engine, launches tool servers, mints phase tokens, reads the gateway's access log and writes each run's audit. Its `api.py` is the HTTP surface and `wiring.py` builds everything from settings. | Trusted. It alone holds the signing key, the Docker socket and the operator key. |
| [`agent-worker`](../../services/agent-worker/) | The data plane. It runs one phase visit per request with the runtime its settings select, and holds nothing but the visit's token. | Untrusted by design. No control depends on it. |
| [`guard-service`](../../services/guard-service/) | The guard chains, called by the gateway's hooks (and by memory-service and the engine) at each guard point. | Trusted. Fails closed. |
| [`memory-service`](../../services/memory-service/) | Two MCP tools, `recall_memory` and `remember`, over a `MemoryStore`. It redacts personal data before storing anything. | Trusted. Fails open: a memory outage costs recall, not the run. |

### `domains/`: the work itself

| Project | What it holds |
|---|---|
| [`example`](../../domains/example/) | The document-research domain, and the reference domain pack. Three phases (Gather, Draft, Review), its own `library` tool server, and the third-party `fetch` server as a shared target. Start here when you build a domain. |
| [`data-science`](../../domains/data-science/) | The data-science domain pack: a six-phase lifecycle (EDA, Cleaning, FeatureEngineering, Modeling, Tuning, Evaluation), with gates, an engine policy, a scorecard and Phoenix evaluations. It imports no ML library. |
| [`ds-tools`](../../domains/ds-tools/) | The data-science domain's tool server: more than 70 tools for loading, cleaning, feature engineering, modeling and evaluation, in its own project so that only its image carries the ML stack. |

A domain pack implements the `DomainPack` protocol in `governor_core.ports.domain` and registers itself under the `governor.domain` entry point. The [getting started guide](getting-started.md#part-2-adapt-it-to-your-own-domain) walks through building one.

### `apps/`

[`mrg-cli`](../../apps/mrg-cli/) is the `mrg` command: submit, follow, cancel and fetch runs; compile gateway policy (`mrg policy compile`); approve tool servers into the pinned tool catalog (`mrg catalog approve`); calibrate decision models; and import history into memory.

### `infra/`: what runs beside the Python services

| Directory | What it is |
|---|---|
| [`compose`](../../infra/compose/) | The whole stack in one `compose.yaml`, with its networks, volumes and overrides (live models, shadow mode, the Pydantic AI runtime). Its README is the operations manual. |
| [`agentgateway`](../../infra/agentgateway/) | The gateway image, its configuration, the model routes (`models/mock.yaml`, `models/live.yaml`) and the compiled policy per domain (`policy/<domain>/`). The policy files are generated: change the lifecycle and run `make policy`, never edit them by hand. |
| [`certs`](../../infra/certs/) | The stack's development CA and per-service certificates, made on every `up`. |
| [`mock-llm`](../../infra/mock-llm/) | A scripted stand-in for the model providers, so the stack and its tests spend nothing. |
| [`phoenix`](../../infra/phoenix/) | Arize Phoenix, for traces and evaluations. |
| [`mem0`](../../infra/mem0/) | The Mem0 server, for the Mem0 memory store. |
| [`decisions`](../../infra/decisions/) | Configuration and calibration records for further decision-model bindings. |
| [`mcp-fetch`](../../infra/mcp-fetch/), [`corpus-web`](../../infra/corpus-web/) | The research domain's third-party `fetch` server and the small web site it may fetch from. |
| `tests` | Tests for the certificate script and the gateway configuration. |

### Everything else

| Path | What it is |
|---|---|
| `templates/` | The starting point for a new package or service, used by `scripts/workspace.py new`. |
| `scripts/` | `workspace.py` (create projects, regenerate the import-linter contracts) and the image checks CI runs. |
| `spikes/` | Throwaway experiments from Phase 0, each ending in a decision record. Outside the workspace and every check; nothing imports them. |
| `docs/design/` | The approved [reference architecture](../design/reference-architecture.md), the [implementation plan](../design/implementation-plan.md) and the [research domain spec](../design/research-domain.md). |
| `docs/decisions/` | Numbered decision records, and the [review queue](../decisions/review-queue.md) of choices made without a person in the loop. |
| `Makefile` | One entry point for every check and for the stack: `make build`, `make stack-up`, `make policy`, and so on. |

## Follow one run through the code

A research run on the compose stack, step by step, with where each step lives:

1. **Submit.** `mrg submit` (`apps/mrg-cli`) posts the run to the engine's `POST /runs` (`services/engine/src/governor_engine/api.py`) with the operator's key.
2. **Launch.** The engine's `WorkflowEngine` (`governor_core/engine/workflow.py`) asks the launcher (`adapters/launcher-docker`) to start the run's `library` container and register it with the gateway on the run's own endpoint, `/runs/<run_id>/mcp`. The engine checks every tool the gateway lists against the pinned tool catalog.
3. **Preflight.** The domain's engine policy (`domains/example/src/governor_example/policy.py`) calls the library's engine-only tools to inspect the corpus and seed the run, under the domain's engine role.
4. **Visit a phase.** For each phase the engine mints a token for the phase's role (`governor_core/engine/tokens.py`, signed by `adapters/identity-local`), primes the prompt with memory, and sends the visit to the agent-worker (`services/agent-worker`).
5. **Run the agent.** The worker runs the reference loop (`packages/governor-runtime`) or Pydantic AI (`adapters/runtime-pydantic-ai`). Model calls go to the gateway's LLM listener through `llm-anthropic` or `llm-openai`. Tool calls go to the gateway's MCP listener with the phase token.
6. **Enforce.** agentgateway checks each call against the compiled role (`infra/agentgateway/policy/example/`), and its hooks send content to guard-service (`services/guard-service`) before it reaches the model or the agent.
7. **End the visit.** The agent calls a transition, or a budget runs out. The domain's gates (`gates.py`) and engine policy can change the outcome, and the engine (`governor_core/engine/transitions.py`, `backtrack.py`) picks the next phase.
8. **Finish.** The engine builds the domain's outcome, screens it at G6, writes the audit log from the gateway's access log (`adapters/gateway-agentgateway`, call log) and the run's records to the run store (`adapters/runstore-fs`), and sends the run's lessons to memory-service through its outbox.

## Where to find things

| Question | Answer |
|---|---|
| Where is a tool's permission enforced? | At agentgateway, by policy compiled from the domain's `lifecycle.yaml` roles (`mrg policy compile`, output in `infra/agentgateway/policy/`). The worker's view of its tools is only a convenience. |
| Where are the prompts? | In each domain pack's `prompts/` directory, one file per phase. |
| Where are model prices? | `governor_core/model_catalog/`, the only price list. A run with a model it can't price is refused before it starts. |
| Where does a phase's budget come from? | The lifecycle's `budgets` block. The gateway and the engine enforce it; the worker's copy only lets it stop cleanly. |
| What does a guard point screen, and how? | [Architecture section 7.6](../design/reference-architecture.md#76-guardrails), and the chains wired in `infra/compose/compose.yaml` under `guard-service`. |
| Why was something done this way? | Search `docs/decisions/` for the subphase or the component. Most READMEs link the record that settled them. |

## How the tests are organized

Tests sit beside the code they test, in each project's `tests/` directory, in layers from cheapest to most expensive:

| Layer | Where | How to run it |
|---|---|---|
| Unit | `tests/unit/` | `make test`, part of `make build`. No network, no Docker. |
| Contract | `tests/contract/`, from the testkit's suites | `make test`. Passing its port's suite is what makes an adapter correct. |
| Policy | `apps/mrg-cli/tests/policy` | `make policy-test`: the compiled policy in a real agentgateway container. Needs Docker. |
| Compose | `apps/mrg-cli/tests/compose`, `domains/ds-tools/tests/parity` | `make stack-up`, then `make stack-test`: scripted runs through the whole stack on the mock model. |
| Live | `apps/mrg-cli/tests/live` | `make live-smoke`: one run per domain on a real model. Needs a provider key and costs a few cents. |

The parity suite (`domains/ds-tools/tests/parity`) replays scenarios ported from GOVERNOR, the system mr-governor replaces, and checks that the data-science domain still behaves the same.
