# governor-runtime-pydantic-ai

An `AgentRuntime` on Pydantic AI 2.84 (architecture 7.7, plan 7.1), built on the mapping spike S3 recorded ([record 0003](../../docs/decisions/0003-spike-s3-pydantic-ai.md)) and the choices in [record 0016](../../docs/decisions/0016-pydantic-ai-runtime.md). It runs one phase visit as one `Agent.run` and declares every `RuntimeCapability`.

- **Model.** `AnthropicGateway` builds Pydantic AI's Anthropic model over an `AsyncAnthropic` client pointed at the gateway's LLM listener, with the phase token as the bearer credential, `max_retries=0`, and a request hook that drops any `x-api-key` and writes the trace context. Settings (cache markers, `thinking`) come from the model catalog, which also prices every response. `GatewayModel` wraps the model with the worker's interceptors (circuit breaker, per-call timeout) and turns Pydantic AI's model errors into the core's `ModelError`.
- **Tools.** The visit's `ToolSession` (the reference runtime's, opened by the composition root) is served as a Pydantic AI toolset, under wire names (`target__tool`), one call at a time. Tool gates run in the toolset's call wrapper, and a call to a tool the visit did not list goes through the same path from `after_model_request` (refused locally, counted as a tool error, published as `ToolCalled`), since Pydantic AI answers unknown names itself; `Inject` uses `RunContext.enqueue`, `Exit` uses `RunContext.cancel`.
- **Finish tool.** `signal_transition` is the structured output. The runtime rejects an undeclared trigger, unparsable arguments, or a success that skips a directive's required tools, with the reference runtime's words.
- **Budgets.** The core's `BudgetLedger` and `BudgetBreaker`, as in the reference runtime (Pydantic AI's own usage limits are off); the deadline is the run's `timeout`.

The agent-worker selects this runtime with `GOVERNOR_RUNTIME='{"kind": "pydantic-ai", "llm_url": ...}'` (plan 7.2).

Loading the adapter sets `PYDANTIC_AI_NO_VERSION_CHECK=1` (unless set) and turns off Pydantic AI's banner, so it never calls `info.pydantic.dev`.

Tests: `tests/unit/` drives visits with Pydantic AI's `FunctionModel` and the core's stub session (hooks, finish rules, budgets, failures), and runs the real Anthropic SDK path against the testkit's mock provider (one HTTP call per turn, no provider key, the catalog's settings, trace context); `tests/contract/` runs the `AgentRuntime` suite; `tests/live/` is an on-demand visit on Haiku 5.5 through agentgateway (its README).
