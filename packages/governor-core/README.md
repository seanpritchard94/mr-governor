# governor-core

The core of mr-governor: the engine, the lifecycle schema, the policy model, the ports, the events and the registry (architecture section 9). It imports nothing else in the workspace, and no vendor SDK; its only dependencies are pydantic, pydantic-settings and PyYAML.

## The kernel (plan 0.3)

| Module | What it holds |
|--------|---------------|
| `governor_core.registry` | `Port[T]` (a port's name, entry-point group `governor.<name>` and fail mode, with a null object for fail-open ports) and `Registry[T]`, which resolves adapters by name from explicit registrations and entry points, importing only the one selected. `parse_options` validates an adapter's own options. |
| `governor_core.config` | `GovernorSettings` (pydantic-settings, `GOVERNOR_` prefix, `__` nesting, unknown fields rejected) and `AdapterSelection` (an adapter name and its options). |
| `governor_core.composition` | `compose(settings_type, wire)`: the one place a service reads its configuration and resolves its adapters. Returns the wired root and a `StartupReport` listing degraded ports. |
| `governor_core.events` | The domain events of principle 6 (`PhaseStarted`, `ToolCalled`, `PhaseFinished`, `RunFinished`) and a synchronous in-process `EventBus` with fail-open or fail-closed subscriptions. |
| `governor_core.types` | Canonical types: `Message` and its blocks (`Section`, `ToolUseBlock`, `ToolResultBlock`), `Source`, `render_section` and `render_sections`, `ToolSpec`, `ToolCall`, `ToolResult`, `Usage` and `Cost`. |
| `governor_core.errors` | Typed startup errors: `ConfigurationError`, `UnknownAdapterError`, `DuplicateAdapterError`, `AdapterOptionsError` (in `registry`) and `AdapterStartError`. |

Startup rules for a port (principle 5):

- An unknown adapter name, a duplicate name or invalid adapter options stop the service, whatever the port's fail mode.
- When a known adapter fails to load or start, a fail-open port (observability, memory) continues with its null object, which the name `none` also selects; the fallback is logged and listed in the `StartupReport`. A fail-closed port (authorization, guards) raises `AdapterStartError` and has no `none` adapter.

An adapter publishes a loader, a callable from its options to a ready instance, under its port's entry-point group:

```toml
[project.entry-points."governor.monitor"]
phoenix = "governor_monitor_phoenix.loader:load"
```

Keep that module light and import the vendor SDK inside the loader.

**Source labels are not a control.** Every `Section` carries a `Source` (instruction, gate, README, tool result, memory, model) so prompt assembly can frame untrusted text as data (`render_section`). Gate text renders unframed, so a gate that quotes a tool result or model text puts the quote in its own section with that source. The worker writes these labels, so guards never rely on them: the guard service screens everything but the instruction sections the engine registered for the visit (architecture section 7.6).

## The lifecycle and policy model (plan 0.5)

- `governor_core.lifecycle`: the lifecycle schema (`LifecycleSchema`), `load_lifecycle`, and `resolve_lifecycle`, which expands goal roles into plain roles, builds engine roles and validates every role against the tool catalog. Also the budget-exhausted trigger order (`choose_budget_exhausted_trigger`).
- `governor_core.policy`: qualified tool names (`QualifiedTool`, `target/tool`), the tool catalog input (`ToolCatalog`, with `engine_only` marks) and the `PolicyModel` (roles, the `deny` overlay and the `catalog` role).

## Ports, hooks, engine policy and decorators (plan 0.4)

| Module | What it holds |
|--------|---------------|
| `governor_core.ports.*` | One module per port of architecture section 6: its `typing.Protocol`, its value types, a null object or stub, and its `Port` (`agent_runtime`, `model`, `tool_session`, `tool_server_launcher`, `run_store`, `credential_issuer`, `policy_compiler`, `call_log`, `decisions`, `memory`, `guard`, `monitor`, `domain`). `governor_core.ports.all.ALL_PORTS` lists them. Only `monitor` (`NoopMonitor`) and `memory` (`NullMemoryStore`, which recalls nothing and refuses writes so the engine's outbox retries) fail open. |
| `governor_core.hooks` | `PhaseGate`, `BaseGate` and the `PhaseHooks` chain (`before_model`, `after_model`, `before_tool`, `after_tool`, each returning `Continue`, `Inject` or `Exit`), runtime capabilities and `check_runtime_supports`. |
| `governor_core.ports.runtime` | `AgentRuntime.run_phase(spec, hooks)`, `PhaseSpec` (prompt sections, gateway URL and token, tier and model, budgets and an absolute deadline, triggers, finish tool, span context) and `PhaseOutcome` (a trigger or the budget that ran out). |
| `governor_core.engine_policy` | `EnginePolicy` (`declared_tools`, `preflight`, `on_phase_start`, `on_phase_end`, `should_halt`, `finalize`), its contexts and results, `NullEnginePolicy` and `resolve_phase_end`. `on_phase_end` runs before the engine closes the phase span. |
| `governor_core.engine_tools` | The engine-side tool facade: `EngineTools` records every denial on the run's `DenialLedger` and raises `ToolAuthorizationError`; `run_policy_hook` fails the run with `MissingGrantError` after any hook that left a denial, whatever the hook did; `verify_declared_tools` is preflight's listing check. |
| `governor_core.decorators` | `decorate(port, interceptor, port=...)` and four interceptors: `Timeout`, `CircuitBreaker`, `BudgetBreaker` (over a shared `governor_core.budget.BudgetLedger`) and `Monitoring`. No retry decorator. |
| `governor_core.types.directives` | `BacktrackDirective`, with qualified tool names. |

Tool names across `ToolSession` are qualified (`target/tool`). The gateway adapter maps them to the wire form, and a model adapter maps them to whatever its provider accepts. A gateway denial is classified by the adapter from a `DenialSignature` table (agentgateway's, `AGENTGATEWAY_DENIALS`, is in `adapters/gateway-agentgateway`), so the core's error type carries no wire detail.

## The model catalog (plan 3.2)

`governor_core.model_catalog` is the only price list (architecture 7.4). A `ModelCatalog` lists `ModelEntry` values: a model id, its provider, its kind (`chat`, or `decisions` for decision models such as Jev), a `ModelPrice` (USD per million tokens for input, output, 5-minute cache writes and cache reads, with optional `long_context` rates that apply to a whole request whose prompt passes a threshold) and `ModelCapabilities` (`prompt_caching`, `thinking`, `parallel_tool_calls`). `default_model_catalog()` reads the shipped `default.yaml` (the current Haiku, Sonnet and Opus models, priced from Anthropic's pricing page on the date it records, and the Jev decision model `jev-1.16.0` at TypeSafe's standard rate, record 0004); `load_model_catalog(path)` reads a deployment's own file. Lookups never guess: `get` returns `None` and `require` raises `UnknownModelError`.

- The engine's preflight (`governor_core.engine.bind_models`) binds each phase's tier to a model id from run configuration and refuses the run, before any paid call, if a phase's tier binds no model, the request's binding names a tier the lifecycle does not declare (the engine's defaults may bind other domains' tiers, which are skipped), or a bound model is unpriced or not a chat model.
- A `ModelClient` adapter meters each call's cost inline from the catalog, and sends cache markers and thinking settings only to models whose capabilities say they take them.
- From 3.3 the policy compiler writes the gateway's cost configuration from the same catalog.

## The model Bridge (plan 3.1)

`governor_core.model_bridge` is the Bridge of architecture 7.4 (record 0018). `BridgeModelClient(protocol, endpoint, post, catalog=...)` is the `ModelClient`: it requires a chat model the catalog prices before any request, sends the protocol's body to the endpoint, raises `ModelCallError` (with `status` and `protocol`) for a missing, 5xx, 408 or unreadable reply and `ModelCallRefused` (a `ModelRequestRefused`, which the circuit breaker ignores) for any other 4xx or an unpriceable model, and meters cost inline. It never retries. A `WireProtocol` (`name`, `path`, `headers`, `encode`, `decode`, `error_text`) does the vendor translation with no I/O; `AnthropicMessages` (`llm-anthropic`) and `OpenAIChat` (`llm-openai`) implement it. An `Endpoint` is the gateway's base URL and fixed headers, and refuses credential headers: the gateway holds the provider key. The HTTP transport is an injected `HttpPost`, so the core takes no HTTP dependency. `ToolNames` maps qualified tool names into a provider's alphabet and length limit and back.
