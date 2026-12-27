# governor-core

The core of mr-governor: the engine, the lifecycle schema, the policy model, the ports, the events and the registry (architecture section 9). It imports nothing else in the workspace.

Subphases 0.3 (kernel) and 0.4 (ports) fill the rest of it. What is here so far:

- `governor_core.lifecycle`: the lifecycle schema (`LifecycleSchema`), `load_lifecycle`, and `resolve_lifecycle`, which expands goal roles into plain roles, builds engine roles and validates every role against the tool catalog. Also the budget-exhausted trigger order (`choose_budget_exhausted_trigger`).
- `governor_core.policy`: qualified tool names (`QualifiedTool`, `target/tool`), the tool catalog input (`ToolCatalog`, with `engine_only` marks) and the `PolicyModel` (roles, the `deny` overlay and the `catalog` role).
