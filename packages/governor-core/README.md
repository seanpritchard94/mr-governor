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

Ports and decorators (0.4) are not here yet.
