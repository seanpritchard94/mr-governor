# governor-core

The heart of mr-governor: the workflow engine, the lifecycle schema, the policy model, the ports every pluggable part implements, the domain events and the registry that finds adapters by name. Everything else in the repository builds on it.

## Where it fits

governor-core is the bottom layer of the workspace (see the [codebase tour](../../docs/guides/codebase-tour.md#the-big-picture)). It imports no other workspace project and no vendor SDK: its only dependencies are pydantic, pydantic-settings and PyYAML. It does not run as a container of its own. Every service, adapter, domain pack and app imports it:

- The **engine service** runs `governor_core.engine.WorkflowEngine` to drive a run through its phases.
- The **agent-worker** uses its ports, hooks and gates to run one phase visit.
- **Adapters** implement its ports (a `typing.Protocol` each), and **domain packs** implement its `DomainPack` port.

The core knows no domain. Phases, roles, tools, metrics and datasets are data a domain pack declares. A test (`tests/unit/test_domain_free.py`) reads every domain's lifecycle and fails if a domain's names appear in core code.

New to the vocabulary (phase, visit, gate, role, port)? See [Words you will meet](../../README.md#words-you-will-meet).

## Using it

Most users never call the core directly: a service's composition root (its `wiring.py`) wires it. You use it directly when you write an adapter, a domain pack or a service. The main areas:

### The kernel

| Module | What it holds |
|--------|---------------|
| `governor_core.registry` | `Port[T]` (a port's name, entry point group `governor.<name>` and fail mode, with a null object for fail-open ports) and `Registry[T]`, which resolves adapters by name from explicit registrations and entry points, importing only the one selected. `parse_options` validates an adapter's own options. |
| `governor_core.config` | `GovernorSettings` (pydantic-settings, `GOVERNOR_` prefix, `__` nesting, unknown fields rejected) and `AdapterSelection` (an adapter name and its options). |
| `governor_core.composition` | `compose(settings_type, wire)`: the one place a service reads its configuration and resolves its adapters (through a `Resolver`). Returns the wired root and a `StartupReport` listing degraded ports. |
| `governor_core.events` | The domain events (`PhaseStarted`, `ToolCalled`, `PhaseFinished`, `RunFinished`) and a synchronous in-process `EventBus` with fail-open or fail-closed subscriptions. Audit, monitoring and memory subscribe to it; the loop never calls them directly. |
| `governor_core.types` | Canonical types: `Message` and its blocks (`Section`, `ToolUseBlock`, `ToolResultBlock`), `Source`, `render_section` and `render_sections`, `ToolSpec`, `ToolCall`, `ToolResult`, `Usage` and `Cost`. |
| `governor_core.errors` | Typed startup errors: `ConfigurationError`, `UnknownAdapterError`, `DuplicateAdapterError`, `AdapterStartError` (and `AdapterOptionsError`, in `registry`). |

A service selects an adapter for each port it wires with one `AdapterSelection` field in its settings, set from the environment:

```sh
GOVERNOR_MONITOR='{"adapter": "phoenix", "options": {"endpoint": "https://phoenix:6006/v1/traces"}}'
# or, field by field:
GOVERNOR_MONITOR__ADAPTER=phoenix
GOVERNOR_MONITOR__OPTIONS='{"endpoint": "https://phoenix:6006/v1/traces"}'
```

pydantic-settings lowercases keys read through `__` nesting, so give options with case-sensitive keys as JSON. `compose` refuses to start when a `GOVERNOR_` variable matches no field, so a typo is never silent.

### The lifecycle and policy model

- `governor_core.lifecycle`: the lifecycle schema (`LifecycleSchema`), `load_lifecycle`, and `resolve_lifecycle`, which expands goal roles into plain roles, builds engine roles and validates every role against the tool catalog. Also the budget-exhausted trigger order (`choose_budget_exhausted_trigger`).
- `governor_core.policy`: qualified tool names (`QualifiedTool`, written `target/tool`), the tool catalog input (`ToolCatalog`, with `engine_only` marks), the `PolicyModel` (roles, the `deny` overlay and the `catalog` role) and the pinned catalog (`policy.pinned`). The gateway's policy is compiled from this model.

### The engine and the visit

| Module | What it holds |
|--------|---------------|
| `governor_core.engine` | `WorkflowEngine` and its parts: transitions, backtracking and its cap, checkpoints, phase tokens (`tokens.py`), prompt priming, the memory outbox, preflight's `bind_models`. |
| `governor_core.ports.runtime` | `AgentRuntime.run_phase(spec, hooks)`, `PhaseSpec` (prompt sections, gateway URL and token, tier and model, budgets and an absolute deadline, triggers, finish tool, span context) and `PhaseOutcome` (a trigger or the budget that ran out). |
| `governor_core.hooks` | `PhaseGate`, `BaseGate` and the `PhaseHooks` chain (`before_model`, `after_model`, `before_tool`, `after_tool`, each returning `Continue`, `Inject` or `Exit`), `RuntimeCapability` and `check_runtime_supports`. |
| `governor_core.gates` | The generic gates every visit gets: `SilenceGate`, `ConsecutiveErrorsGate`, `InvalidTriggerGate`, `RejectedFinishGate` (`generic_gates`). The worker builds them per visit. |
| `governor_core.engine_policy` | `EnginePolicy` (`declared_tools`, `preflight`, `on_phase_start`, `on_phase_end`, `should_halt`, `finalize`), its contexts and results, `NullEnginePolicy` and `resolve_phase_end`. `on_phase_end` runs before the engine closes the phase span. |
| `governor_core.engine_tools` | The engine-side tool facade: `EngineTools` records every denial on the run's `DenialLedger` and raises `ToolAuthorizationError`; `run_policy_hook` fails the run with `MissingGrantError` after any hook that left a denial, whatever the hook did; `verify_declared_tools` is preflight's listing check. |
| `governor_core.decorators` | `decorate(target, interceptor, port=...)` and four interceptors: `Timeout`, `CircuitBreaker`, `BudgetBreaker` (over a shared `governor_core.budget.BudgetLedger`) and `Monitoring`. Also `DecisionFallback`, a `DecisionClient` that asks its links in order (by default the decision model, then the LLM judge) and applies the use's fail mode when all of them fail. There is deliberately no retry decorator: LLM retries belong to the gateway, and tool calls are never retried automatically. |
| `governor_core.guard_chain`, `output_guard` | The guard chain over `Guard` adapters, and G6, the final-output guard. |
| `governor_core.decisions`, `questions` | Decision policies, calibration, and the catalog of decision questions (`questions/core.yaml`). |
| `governor_core.memory`, `memory_policy` | memory-service's tool contract (`recall_memory`, `remember`) and a domain's memory policy. |
| `governor_core.telemetry` | The span contract: span names and `governor.*` attributes. |

Tool names across `ToolSession` are qualified (`target/tool`). The gateway adapter maps them to the wire form, and a model adapter maps them to whatever its provider accepts. A gateway denial is classified by the session from a table of `GatewaySignature` values (agentgateway's, `AGENTGATEWAY_DENIALS`, is in [`adapters/gateway-agentgateway`](../../adapters/gateway-agentgateway/)), so the core's error type carries no wire detail.

**Source labels are not a control.** Every `Section` carries a `Source` (instruction, gate, README, tool result, memory, model) so prompt assembly can frame untrusted text as data (`render_section`). Gate text renders unframed, so a gate that quotes a tool result or model text puts the quote in its own section with that source. The worker writes these labels, so guards never rely on them: the guard service screens everything but the instruction sections the engine registered for the visit ([architecture 7.6](../../docs/design/reference-architecture.md#76-guardrails)).

### The model catalog

`governor_core.model_catalog` is the only price list. A `ModelCatalog` lists `ModelEntry` values: a model id, its provider, its kind (`chat`, or `decisions` for decision models such as Jev), a `ModelPrice` (USD per million tokens for input, output, 5-minute cache writes and cache reads, with optional `long_context` rates that apply to a whole request whose prompt passes a threshold) and `ModelCapabilities` (`prompt_caching`, `thinking`, `parallel_tool_calls`). `default_model_catalog()` reads the shipped `model_catalog/default.yaml` (Anthropic's Haiku, Sonnet and Opus models priced on the date the file records, one OpenRouter entry, and the Jev decision model `jev-1.16.0`); `load_model_catalog(path)` reads a deployment's own file. Lookups never guess: `get` returns `None` and `require` raises `UnknownModelError`.

- The engine's preflight (`governor_core.engine.bind_models`) binds each phase's tier to a model id from run configuration and refuses the run, before any paid call, if a phase's tier binds no model, the request's binding names a tier the lifecycle does not declare (the engine's defaults may bind other domains' tiers, which are skipped), or a bound model is unpriced or not a chat model.
- A `ModelClient` adapter meters each call's cost inline from the catalog, and sends cache markers and thinking settings only to models whose capabilities say they take them.
- The policy compiler writes the gateway's cost configuration from the same catalog.

To add a model, add an entry to `default.yaml` (or to a deployment's own catalog file) with its price and capabilities.

### The model Bridge

`governor_core.model_bridge` splits a `ModelClient` into the HTTP call, which the core owns, and the vendor's wire format, which an adapter owns. `BridgeModelClient(protocol, endpoint, post, catalog=...)` is the `ModelClient`: it requires a chat model the catalog prices before any request, sends the protocol's body to the endpoint, raises `ModelCallError` (with `status` and `protocol`) for a missing, 5xx, 408, 429 or unreadable reply and `ModelCallRefused` (which the circuit breaker ignores) for any other 4xx, a 429 that matches the client's `limit_refusal` signature (the gateway refusing a call over the caller's own limit; any other 429 is a provider-wide rate limit), or an unpriceable model, and meters cost inline. It never retries.

- A `WireProtocol` (`name`, `path`, `headers`, `encode`, `decode`, `error_text`) does the vendor translation with no I/O. `AnthropicMessages` ([`llm-anthropic`](../../adapters/llm-anthropic/)) and `OpenAIChat` ([`llm-openai`](../../adapters/llm-openai/)) implement it.
- An `Endpoint` is the gateway's base URL and fixed headers. It refuses credential headers: the gateway holds the provider key, never the worker.
- The HTTP transport is an injected `HttpPost`, so the core takes no HTTP dependency.
- `ToolNames` maps qualified tool names into a provider's alphabet and length limit, and back.

## Extension points

The core is extended by adding code beside it, never by editing it. The seams are the ports.

### The ports

A port is a small `typing.Protocol` in `governor_core.ports`, with a `Port` value that names it and sets its fail mode. `governor_core.ports.all.ALL_PORTS` lists them all. Each port module also holds a stand-in (a null object or a stub) used by bare services and tests.

| Port name | Protocol (module) | Entry point group | Fails | Core stand-in | Adapters |
|---|---|---|---|---|---|
| `agent_runtime` | `AgentRuntime` (`ports.runtime`) | none used: the worker picks a runtime with `GOVERNOR_RUNTIME` | closed | `StubAgentRuntime` | [`governor-runtime`](../governor-runtime/) (`ReferenceRuntime`), [`runtime-pydantic-ai`](../../adapters/runtime-pydantic-ai/) |
| `model` | `ModelClient` (`ports.model`) | `governor.model` | closed | `StubModelClient` | [`llm-anthropic`](../../adapters/llm-anthropic/) (`anthropic`), [`llm-openai`](../../adapters/llm-openai/) (`openai`) |
| `tool_session` | `ToolSession` (`ports.tools`) | none used: services open sessions in their wiring | closed | `StubToolSession` | [`governor-runtime`](../governor-runtime/) (`McpToolSession`, via `open_mcp_session`) |
| `tool_server_launcher` | `ToolServerLauncher` (`ports.launcher`) | `governor.tool_server_launcher` | closed | `StubToolServerLauncher` | [`launcher-docker`](../../adapters/launcher-docker/) (`docker`) |
| `run_store` | `RunStore` (`ports.run_store`) | `governor.run_store` | closed | `InMemoryRunStore` | [`runstore-fs`](../../adapters/runstore-fs/) (`fs`) |
| `credential_issuer` | `CredentialIssuer` (`ports.credentials`) | `governor.credential_issuer` | closed | `StubCredentialIssuer` | [`identity-local`](../../adapters/identity-local/) (`local`) |
| `policy_compiler` | `PolicyCompiler` (`ports.policy_compiler`) | `governor.policy_compiler` | closed | `StubPolicyCompiler` | [`gateway-agentgateway`](../../adapters/gateway-agentgateway/) (`agentgateway`) |
| `call_log` | `CallLog` (`ports.call_log`) | `governor.call_log` | closed | `InMemoryCallLog` | [`gateway-agentgateway`](../../adapters/gateway-agentgateway/) (`agentgateway`) |
| `decisions` | `DecisionClient` (`ports.decisions`) | `governor.decisions` | closed | `StubDecisionClient` | [`decisions-api`](../../adapters/decisions-api/) (`decisions-api`), [`decisions-llm-judge`](../../adapters/decisions-llm-judge/) (`llm-judge`), [`decisions-keys`](../../adapters/decisions-keys/) (`decisions-keys`, a decorator over another client), [`guard-promptguard`](../../adapters/guard-promptguard/) (`promptguard`) |
| `memory` | `MemoryStore` (`ports.memory`) | `governor.memory` | open | `NullMemoryStore` (name `none`) | [`memory-fs`](../../adapters/memory-fs/) (`fs`), [`memory-mem0`](../../adapters/memory-mem0/) (`mem0`) |
| `guard` | `Guard` (`ports.guard`) | `governor.guard` | closed | `StubGuard` (a fixed verdict, no default) | [`guard-rules`](../../adapters/guard-rules/) (`regex`, `size-limit`), [`guard-presidio`](../../adapters/guard-presidio/) (`presidio`), [`guard-remote`](../../adapters/guard-remote/) (`guard-service`) |
| `monitor` | `Monitor` (`ports.monitor`) | `governor.monitor` | open | `NoopMonitor` (name `none`) | [`monitor-phoenix`](../../adapters/monitor-phoenix/) (`phoenix`) |
| `domain` | `DomainPack` (`ports.domain`) | `governor.domain` | closed | `StubDomainPack` | [`example`](../../domains/example/) (`example`), [`data-science`](../../domains/data-science/) (`data-science`) |

The name in parentheses is the adapter's entry point name: the value you put in `"adapter"` to select it. Services can also register in-tree adapters with `Registry.register`; for example the engine registers the stand-ins as `memory` (run store, call log) and `stub` (launcher, credential issuer) for a bare engine and tests.

One more entry point group is not a port: `governor.tool_server`, where a tool server package registers a no-argument factory of its `KitServer` so `mrg catalog approve` can list an image's tools offline (see [governor-mcp-kit](../governor-mcp-kit/)).

### How the registry resolves an adapter

`Registry(PORT)` reads entry point metadata only. Nothing is imported until configuration selects an adapter, and then only that adapter's entry point module, so a vendor SDK is needed only when it is used. Registries are built by composition roots and passed down through constructors; there is no global registry to look up.

Startup rules for a port:

- An unknown adapter name, a duplicate name or invalid adapter options stop the service, whatever the port's fail mode.
- When a known adapter fails to load or start, a **fail-open** port (`monitor`, `memory`) continues with its null object, which the name `none` also selects. The fallback is logged and listed in the `StartupReport`. `NullMemoryStore` recalls nothing and refuses writes, so the engine's outbox keeps the items and retries.
- A **fail-closed** port (every other one: authorization, guards, audit, run isolation) raises `AdapterStartError` and has no `none` adapter. There is no "off" mode for a control.

### Adding an adapter

1. Create the project: `uv run python scripts/workspace.py new package adapters/<port>-<vendor>` (see [contributing](../../docs/contributing.md#adding-a-package)).
2. Implement the port's Protocol. Translate vendor types and exceptions into the core's types inside the adapter: nothing from the vendor SDK may leave it.
3. Write a loader, a callable from the adapter's options to a ready instance. Validate the options first with `parse_options` and a Pydantic model with `extra="forbid"`, so a typo fails loudly. Keep the loader's module light and import the vendor SDK inside the loader. For example, `adapters/memory-fs/src/governor_memory_fs/loader.py`:

   ```python
   class FsMemoryStoreOptions(BaseModel):
       model_config = ConfigDict(extra="forbid", frozen=True)
       root: str = Field(min_length=1)


   def load(options: AdapterOptions) -> MemoryStore:
       parsed = parse_options(FsMemoryStoreOptions, options)
       ...
       return FsMemoryStore(root)
   ```

4. Publish the loader under the port's entry point group in the adapter's `pyproject.toml`:

   ```toml
   [project.entry-points."governor.memory"]
   fs = "governor_memory_fs.loader:load"
   ```

5. Run the port's contract suite from [governor-testkit](../governor-testkit/) in the adapter's `tests/contract/`. Passing it is what makes the adapter correct; `make test` fails for an adapter without one.
6. Select it in a service's settings, for example `GOVERNOR_STORE='{"adapter": "fs", "options": {"root": "/memory"}}'` for memory-service. Which field names a port depends on the service: read its `settings.py`.

To wrap an existing adapter with cross-cutting behavior (a timeout, a breaker, monitoring), use `governor_core.decorators.decorate` in the composition root rather than editing the adapter.

### Adding a port

A new port is a change to the core: a Protocol, its value types and a `Port` in a new `governor_core.ports` module, an entry in `ALL_PORTS`, a contract suite in the testkit (and an entry in its `CONTRACTS`), and a row in [architecture section 6](../../docs/design/reference-architecture.md#6-ports). Keep it small: split separate concerns into separate Protocols.

## Tests

Unit tests live in `tests/unit/` and need no network:

```sh
uv run pytest packages/governor-core/tests
```

The core cannot import the testkit, so the contract suites for the core's own stand-ins run from the testkit, in `packages/governor-testkit/tests/contract/test_core_adapters.py`.

## Learn more

- [Reference architecture](../../docs/design/reference-architecture.md): [principles](../../docs/design/reference-architecture.md#4-principles), [ports](../../docs/design/reference-architecture.md#6-ports), [package layout](../../docs/design/reference-architecture.md#9-deployment-and-repository-layout).
- [Codebase tour](../../docs/guides/codebase-tour.md), including "Follow one run through the code".
- Decision records: [0004](../../docs/decisions/0004-spike-s4-decision-model.md) (the decision model and Jev's price), [0034](../../docs/decisions/0034-model-client-bridge.md) (the model Bridge), [0035](../../docs/decisions/0035-decision-policies-and-calibration.md) (decision policies and calibration).
- [`calibration/`](calibration/): the labelled sets the core's shipped calibration records were fitted on (not part of the wheel; the records themselves are in `src/governor_core/decisions/records/`).
