# governor-runtime-pydantic-ai

An agent runtime built on [Pydantic AI](https://ai.pydantic.dev) (pinned at 2.84.0). It runs one phase visit as one Pydantic AI `Agent.run`, under the same tool constraints, gates and budgets as the built-in reference runtime. It exists to show that the agent loop is a replaceable part: the engine and gateway enforce the rules, whichever loop the worker runs.

## Where it fits

This is an adapter: it implements the `AgentRuntime` port (`governor_core.ports.runtime`). It runs in the **agent-worker** container, as an alternative to the reference runtime in [`packages/governor-runtime`](../../packages/governor-runtime/). The worker calls `run_phase` once per phase visit. The runtime then calls:

- the gateway's **LLM listener** (Anthropic Messages wire) for model calls, with the visit's phase token as its only credential;
- the visit's `ToolSession`, which the worker opens on the gateway's MCP endpoint, for tool calls.

Like every runtime, it is not a security boundary. The gateway checks every tool and model call against the visit's token and the compiled role, so nothing here is trusted to enforce access. See [architecture section 7.7](../../docs/design/reference-architecture.md#77-agent-harness-the-reference-runtime-and-pydantic-ai) and the [codebase tour](../../docs/guides/codebase-tour.md#follow-one-run-through-the-code).

How the visit maps onto Pydantic AI:

- **Model.** `AnthropicGateway` builds Pydantic AI's Anthropic model over an `AsyncAnthropic` client pointed at the LLM listener, with the phase token as the bearer credential and `max_retries=0`. A request hook drops any `x-api-key` header and writes the trace context. Cache markers and `thinking` come from the model catalog, which also prices every response. `GatewayModel` wraps the model with the worker's interceptors (circuit breaker, per-call timeout) and turns Pydantic AI's model errors into the core's `ModelError`.
- **Tools.** The visit's `ToolSession` is served as a Pydantic AI toolset, under wire names (`target__tool`), one call at a time. Tool gates run in the toolset's call wrapper. A call to a tool the visit did not list goes through the same path (refused locally or denied by the gateway, counted as a tool error, published as `ToolCalled`), and the model sees that result instead of Pydantic AI's own "Unknown tool name" text. A gate's `Inject` uses `RunContext.enqueue`, and `Exit` uses `RunContext.cancel`.
- **Finish tool.** `signal_transition` is the structured output. The runtime rejects an undeclared trigger, unparsable arguments, or a success that skips a directive's required tools, with the same words as the reference runtime.
- **Budgets.** The core's `BudgetLedger` and `BudgetBreaker`, as in the reference runtime. Pydantic AI's own usage limits are off, and the deadline is the run's `timeout`.
- **Capabilities.** It declares every `RuntimeCapability` (`PYDANTIC_AI_CAPABILITIES`), so the worker accepts any domain's gates with it.

## Using it

This runtime has no entry point. The agent-worker selects a runtime by the `kind` field of `GOVERNOR_RUNTIME` (`PydanticAIRuntimeSettings` in `services/agent-worker/src/governor_agent_worker/settings.py`), and its composition root (`pydantic_ai_runtime` in `wiring.py`) imports this package only when it is selected.

```
GOVERNOR_RUNTIME='{"kind": "pydantic-ai", "llm_url": "https://agentgateway:4443", "llm_ca_bundle": "/certs/ca/ca.crt"}'
```

| Field | Meaning |
|---|---|
| `kind` | `pydantic-ai` (the default, `reference`, is the reference runtime). |
| `llm_url` | The gateway's LLM listener (Anthropic Messages wire). Required. |
| `llm_ca_bundle` | The CA bundle that verifies the listener; the system store if unset. |
| `model_catalog` | A model catalog file in place of the core's default. Use the file the engine reads. |

The runtime builds its own model client per visit, so it ignores `GOVERNOR_MODEL` (the worker logs a warning if it is set). The per-call timeout and breaker come from `GOVERNOR_MODEL_RESILIENCE__*`, as for the reference runtime.

On the compose stack, `make stack-up MRG_RUNTIME=pydantic-ai` adds `infra/compose/runtime-pydantic-ai.yaml`, which sets the value above.

Importing the runtime sets `PYDANTIC_AI_NO_VERSION_CHECK=1` (unless already set) and turns off Pydantic AI's banner, so it never calls `info.pydantic.dev`: the worker's only egress is the gateway. An image that ships it should still set the variable itself.

## Extension points

- **The port.** It implements `AgentRuntime` and passes `AgentLoopContract` from `governor_testkit.contracts.runtime` (the same scripts the reference runtime runs). Another agent framework would be a sibling adapter that passes the same suite. Runtimes are not loaded through the registry today: adding one also means adding a settings `kind` and a builder to the agent-worker's `settings.py` and `wiring.py`.
- **The model factory.** `PydanticAIRuntime` takes any `ModelFactory`, a callable that opens the visit's Pydantic AI model for a `PhaseSpec` and its catalog entry. `AnthropicGateway` is the production one. `client_models(client)` wraps any core `ModelClient` as a factory: requests reach the client in the canonical format and answers come back as Pydantic AI's. The contract and parity suites use it to drive this runtime with the testkit's scripted model.
- **Interceptors.** `model_interceptors` wrap every model request, first outermost. The worker passes its circuit breaker, then its timeout.

The Pydantic AI and Anthropic SDK versions are pinned exactly; the contract suite gates every upgrade ([decision record 0003](../../docs/decisions/0003-spike-s3-pydantic-ai.md), "Version churn").

## Tests

```
uv run pytest adapters/runtime-pydantic-ai
```

- `tests/unit/` drives visits with Pydantic AI's `FunctionModel` and the core's stub session (hooks, finish rules, budgets, failures), and runs the real Anthropic SDK path against the testkit's mock provider (one HTTP call per turn, no provider key, the catalog's settings, trace context).
- `tests/contract/` runs `AgentLoopContract` through `client_models`.
- The parity suite (`domains/ds-tools/tests/parity`) runs every scenario on this runtime too: in process, over HTTP through the agent worker, and through the compose stack with `MRG_RUNTIME=pydantic-ai`.
- `tests/live/` is an on-demand visit on a real model through agentgateway. It is skipped unless `MRG_LIVE_GATEWAY` is set; [its README](tests/live/README.md) has the steps.

## Learn more

- [Decision record 0003](../../docs/decisions/0003-spike-s3-pydantic-ai.md): spike S3, how the port maps onto Pydantic AI.
- [Decision record 0016](../../docs/decisions/0016-pydantic-ai-runtime.md): the choices made building it.
- [Decision record 0037](../../docs/decisions/0037-runtime-comparison.md): the comparison with the reference runtime.
- [`services/agent-worker`](../../services/agent-worker/): the composition root that selects it.
