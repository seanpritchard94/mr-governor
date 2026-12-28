# 0016: The Pydantic AI runtime adapter

**Status:** Accepted · **Date:** 2026-12-28 · **Subphase:** 7.1 · **Code:** [`adapters/runtime-pydantic-ai/`](../../adapters/runtime-pydantic-ai/README.md)

## Context

Plan 7.1 builds `runtime-pydantic-ai` on the mapping spike S3 recorded ([0003](0003-spike-s3-pydantic-ai.md)). Architecture 7.7's table maps the MCP gateway URL and token to Pydantic AI's `MCPToolset` (with `process_tool_call` polling job handles) and the budgets to `UsageLimits`. Since S3, the reference runtime (1.5) and the worker (2.1, 2.2, 3.5) grew a `ToolSession` that renews the phase token, classifies agentgateway's denials and polls job handles, and a budget breaker that serialises model calls under a cost limit. The adapter may import only the core and the MCP kit (import-linter), so it cannot name either directly.

## Decision

1. **Tools come from the visit's `ToolSession`, not `MCPToolset`.** The adapter serves the session as a Pydantic AI toolset (`AbstractToolset`), injected by the composition root as the reference runtime's is. Both runtimes then share one MCP client: the same token refresh, denial classification, job polling and tool-call counting (job-status polls excluded), and the model sees a result's text, not its structured content (0003, "Structured content replaces text"). Tool names go to the model as `target__tool`, the mapping `llm-anthropic` uses.
2. **Tool gates run in the toolset's call wrapper.** Pydantic AI skips its tool hooks when a call fails (0003 note 6). Running `before_tool` and `after_tool` in one wrapper keeps success and failure paths alike. Model gates use the capability's `before_model_request` and `after_model_request`; the finish tool's `before_tool` uses `before_output_validate`. Failed calls are `ToolFailed`, which adds no retry text and spends no retry budget.
3. **Budgets use the core's ledger, not `UsageLimits`.** Each model request runs through `BudgetBreaker` in the capability's `wrap_model_request`, which keeps 3.5's guarantee (under a cost limit one model request at a time, so a visit overshoots by at most one call) and the reference runtime's rules (a spent tool-call budget still lets the model finish). Pydantic AI makes one model request per step, so serialising costs nothing. `UsageLimits` is passed with no request limit; the deadline is `Agent.run(timeout=...)`.
4. **Pydantic AI's retry budgets are 100**, far above the gates' limits; if one runs out the visit ends with the turns budget exhausted (0003, "Retry budgets").
5. **Tools run one at a time** (`sequential` on each tool), in the model's order, as in the reference runtime and GOVERNOR; ds-tools writes one ledger.
6. **The finish rules and their words are the reference runtime's**: an undeclared trigger, unparsable arguments, or a success before a directive's required tools is rejected (`ModelRetry`) and the model asked again. `SignalTransition` moved into the core (`governor_core.types.finish`) so both runtimes parse it the same way.

## Consequences

- Architecture 7.7's table now names the toolset over `ToolSession` and the core's ledger.
- Measured live (Haiku 5.5, one visit, through agentgateway v1.8.1's LLM listener): the runtime's catalog-metered cost equalled the gateway's (`agw.ai.usage.cost.total`, $0.00017 for two calls), and prompt caching worked (590 tokens written, then read).
- Pydantic AI still writes model-facing text of its own: the re-prompt after a text-only turn and the retry wording around a rejected finish call (0003, "The harness writes text the engine cannot register"; 6.1).
- The worker selects this runtime with `GOVERNOR_RUNTIME` (7.2): the LLM listener URL and CA bundle are in that setting, the image sets `PYDANTIC_AI_NO_VERSION_CHECK=1`, the worker's breaker and timeout run as `model_interceptors`, and the startup check reads the selected runtime's declared capabilities.
- A call to a tool the visit did not list is routed through the toolset's call path from `after_model_request` (7.2), so the tool gates, the error count and the `ToolCalled` event match the reference runtime. From 7.3 the model sees that path's result too (the gateway's denial, or the local refusal), which replaces Pydantic AI's "Unknown tool name" text in the next request.
- 7.3 proves the runtime on the same scripts as the reference runtime: the runtime loop contract (`AgentLoopContract` in the testkit) and every parity scenario, in process and over HTTP, drive it through `client_models`, a model factory over any core `ModelClient`; the compose stack runs it with `make stack-up MRG_RUNTIME=pydantic-ai`. Because the run executes under the engine's `span_context`, the worker's tool spans nest under the engine's phase spans in Phoenix (checked through the stack), which the reference runtime's do not before 3.4.
