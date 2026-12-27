# 0003: Spike S3, Pydantic AI

**Status:** Accepted · **Date:** 2026-12-27 · **Spike:** S3 (plan 0.2) · **Feeds:** 0.4, 7.1 · **Code:** [`spikes/s3-pydantic-ai/`](../../spikes/s3-pydantic-ai/README.md)

## Context

Architecture section 7.7 names Pydantic AI as the first third-party runtime behind `AgentRuntime.run_phase(spec, hooks)`, and says its API names should be confirmed in a spike. Plan 0.4 must check the `PhaseHooks` interface against this spike before freezing it. The question: does every `PhaseHooks` point (`before_model`, `after_model`, `before_tool`, `after_tool`, each returning `Continue`, `Inject` or `Exit`) and every `PhaseSpec` field have a real Pydantic AI equivalent? The plan's S3 row adds MCP over streamable HTTP with an auth header, wrapping a tool call for job polling, usage limits, per-call usage, trace propagation through its HTTP clients, and whether the system prompt text reaches the model unchanged, since G1 matches registered sections inside it (architecture 7.6).

The spike pinned `pydantic-ai-slim` 2.84.0 (released 2026-12-23), with MCP SDK 2.4.1, `fastmcp-slim` 4.2.11 and `anthropic` 2.25.0 on Python 3.14, and tested 45 small examples against Pydantic AI's `FunctionModel` and a fake gateway (an MCP server over streamable HTTP behind a bearer-token check, plus a fake Anthropic Messages endpoint). No provider key was used.

## Decision

**Every hook point and every `PhaseSpec` field maps onto Pydantic AI 2.84. Nothing needs a workaround outside the adapter.** 0.4 froze the interface (`governor_core.hooks`, `governor_core.ports.runtime.PhaseSpec`) before this record merged. The spike's tests use its own earlier sketch (`port.py`), so the recheck below maps each frozen field and says which mappings the tests cover. No change to the frozen interface was found to be needed, and the Pydantic AI adapter can declare every `RuntimeCapability` as supported.

| Port | Pydantic AI 2.84 |
|------|------------------|
| Prompt sections | `Agent(instructions=[...])`: joined with a blank line into one system block, unchanged, on every request |
| MCP gateway URL and phase token | `MCPToolset(url, headers=...)` or a shared `httpx2.AsyncClient` carrying the header; `headers` may be a function of the run context |
| Model tier | `AnthropicModel(<model id>, provider=...)` over an `AsyncAnthropic(base_url=<LLM listener>, auth_token=<phase token>)` client |
| Turn, tool-call and cost budgets | `UsageLimits(request_limit, tool_calls_limit, cost_limit)`. The adapter writes the catalog price into `response.usage.cost`, so `cost_limit` binds on our price list |
| Deadline and engine cancel | `agent.run(timeout=..., cancellation_token=...)`; both keep the history and usage |
| Span context | Attach `propagate.extract(carrier)` around the run |
| Finish tool (`signal_transition`) | `ToolOutput(StructuredDict(schema, name="signal_transition"))`; the schema reaches the model unchanged |
| `PhaseGate` chain | One capability (`AbstractCapability`) with `before_model_request`, `after_model_request`, `before_tool_execute`, `after_tool_execute`, and `before_output_validate` for the finish tool |
| `Inject` | `RunContext.enqueue(text)`: into the request being prepared (model hooks), or right after the tool's result in the same user turn (after a tool), which is GOVERNOR's layout |
| `Exit` | Record the decision in the run's deps and call `RunContext.cancel()`; the adapter turns the `RunCancelled` into a `PhaseOutcome`. (Alternative: `SkipModelRequest` with a synthesized `signal_transition` call, which ends the run normally.) |
| Job polling | `MCPToolset(process_tool_call=...)` polls job handles inside one tool call: no model turns, and the polls are not counted as tool calls |
| Per-call usage | `ModelResponse.usage` on every response, also seen in `after_model_request` |
| Trace propagation | An `httpx2` request hook calling the OpenTelemetry propagator (or `HTTPX2ClientInstrumentor`) on the client shared by the model and the toolset |

**Notes for the 7.1 adapter, from the recheck against the frozen interface:**

1. **`Inject` from `before_tool` does not skip the call, and `Exit` from `before_model` makes no call** (as `governor_core.hooks` defines them). The adapter holds a `before_tool` injection and enqueues it after the tool's result, the same placement as `after_tool`; on a `before_model` exit it cancels the run and answers the request with an empty `SkipModelRequest` response. `test_02` covers both. Refusing the call (`SkipToolExecution(message)`) would also work, so the frozen choice costs nothing.
2. **The finish tool has its own hook semantics.** Pydantic AI treats `signal_transition` as an output tool, so tool hooks do not fire for it. Adapters call `before_tool` for it, and never `after_tool`, because the visit ends. The frozen hooks give a gate no way to refuse one call, so GOVERNOR's invalid-trigger gate (reject, then exit on the third) splits in two: **the runtime rejects a trigger outside the finish schema's enum** (built from `PhaseSpec.triggers`) and asks the model again, and the gate only counts and returns `Exit` on the third attempt. Every runtime must do that rejection, so it belongs in the 7.3 contract suite.
3. **`Exit` is cooperative:** it takes effect at the next await, and a tool already running finishes or is torn down. The engine's deadline and job cancellation (1.1, 1.4) stay the binding stops.
4. **The 0.4 review queue expected different APIs** (a history processor, driving `Agent.iter()` node by node). Capability hooks are simpler and cover every point, so `iter()` is not needed.
5. **The chain is lazy, as in `governor_core.hooks`:** gates after the first `Exit` are not asked. **Frozen gates are synchronous, and `Inject` carries typed sections.** The adapter calls the gates from its async hooks, and renders each injected `Section` to text before `enqueue`. The sketch used async gates and plain strings, which changes nothing in the mapping.
6. **Tool errors skip Pydantic AI's tool hooks.** `MCPToolset` turns an `isError` result into a retry for the model, and a retry skips both `after_tool_execute` and `on_tool_execute_error`; a failed job, raised as a retry by the polling wrapper, does the same. So the adapter runs `after_tool` (with an error outcome) and records the event from its call wrapper, `process_tool_call`. Without that, a consecutive-errors gate never fires and the visit's error count stays at zero. `test_02` covers an `isError` result and a failed job.

**Recheck of the frozen `PhaseSpec`, field by field.** "Tested" means a spike test covers the mapping (with the sketch's equivalent field); "read" means it was checked against Pydantic AI's API only.

| Frozen field | Pydantic AI | Evidence |
|--------------|-------------|----------|
| `system` | Rendered sections, as `instructions` | tested (plain text sections) |
| `messages` | `agent.run(message_history=...)`, converted to `ModelRequest` parts; the last user turn can be the `user_prompt` | read |
| `mcp_url`, `token` | `MCPToolset(url, http_client=<client with the bearer header>)` | tested |
| `model_tier`, `model` | `AnthropicModel(spec.model)`; the tier is for logs only. The sketch looked the id up from the tier instead | tested (id from a lookup) |
| `budgets` | `UsageLimits(request_limit=turns, tool_calls_limit=tool_calls, cost_limit=cost_usd)` | tested |
| `deadline` | `timeout=` the seconds left until it | tested (as seconds) |
| `triggers`, `finish_tool` | `ToolOutput(StructuredDict(finish_tool schema))`; the trigger enum comes from `triggers` | tested (schema passed through) |
| `directive` | Nothing in Pydantic AI; its text reaches the model through `system` or `messages`, and who renders it is not settled here | read |
| `span_context` | `context.attach(propagate.extract(...))` around the run | tested |
| `run_id`, `phase`, `visit` | Span attributes and the `GateContext`; not sent to Pydantic AI | read |

The frozen spec has no LLM listener URL: the worker reads it from its own settings, as the sketch's `llm_base_url` stood in for.

## Consequences

Findings that change other subphases. Each is also logged in the review queue.

- **Structured content replaces text for the model (1.1, 1.2, 1.5).** When an MCP result has structured content and only text blocks, Pydantic AI gives the model the structured content and drops the text, while the reference runtime gives it the text. Plan 1.2 adds structured content (a shape, a refusal code) to tools that gates read, so the MCP kit's structured content should always carry the human-readable message too, and both runtimes then show the model the same information.
- **A gateway 403 can lose its status (S1, 0.4, 1.5).** MCP SDK 2.4 keeps a denial's JSON-RPC error code only when the 403 body is a JSON-RPC error; otherwise it reports a generic `-32603 "Server returned an error response"`. The engine's tool facade (0.4) must raise a typed authorization error on a 403, so either agentgateway's denial body is JSON-RPC (S1 checks) or the facade and `ToolSession` detect the 403 at the HTTP layer, as the spike's `httpx2` response hook does.
- **The harness writes text the engine cannot register (6.1, 6.3).** Pydantic AI adds model-facing text of its own: notes on text that resembles a framework frame (in a mid-conversation system-role turn, templated with the tool's name), retry prompts ("Please include your response in a tool call.") and validation feedback. G1 would screen it as untrusted and may flag it, since it is instructional. Registration (architecture 7.6) needs a way for a runtime adapter to declare its fixed templates, and stripping must cover system-role turns as well as the system text (open review finding 3).
- **MCP trace context travels in `_meta` (3.4, S2).** The Anthropic SDK sends `traceparent` itself. The MCP client sends no header, only `params._meta.traceparent` in each JSON-RPC request. The adapter adds the header with its request hook. S2 should record which one agentgateway reads. The `Monitor` adapter (1.6) must instrument `httpx2`, which Pydantic AI 2.x and its SDKs use, not only `httpx`; `opentelemetry-instrumentation-httpx` 0.67b2 ships `HTTPX2ClientInstrumentor` for it.
- **Worker egress (7.1).** Pydantic AI fetches `https://info.pydantic.dev/versions.json` daily unless `PYDANTIC_AI_NO_VERSION_CHECK=1`. The worker image must set it, since its only egress is the gateway.
- **Retry budgets (7.1).** Pydantic AI allows one output retry by default, so a text-only answer ends the run before a silence gate can count. The adapter sets the retry budgets above the gates' limits and maps `OutputRetriesExceeded` and `ToolRetriesExceeded` to a budget-exhausted exit. These retries are new model turns that the turn budget counts, not resent calls.
- **No client retries (7.1).** The Anthropic SDK resends a call that got 408, 409, 429 or 5xx, twice by default. LLM retries belong to the gateway (CLAUDE.md), so the adapter builds its client with `max_retries=0` and ends the visit on a model error. The reference runtime's client (3.x) needs the same setting. The `ModelClient` contract suite should check that one HTTP call goes out per model turn.
- **Usage conventions (0.3).** Pydantic AI's `input_tokens` includes cache reads and writes. The canonical cost type should say which convention it uses, so both runtimes price calls the same way.
- **Model ids, not tier names, on the wire (3.1, 7.1).** Pydantic AI picks a model profile and its default prices from the model name, so the worker should send the catalog's model id for the tier, not a tier alias.
- **Version churn.** Pydantic AI went from 2.0 (June 2026) to 2.84 (December 2026), and MCP SDK 2.x speaks a newer protocol (`server/discover`, protocol 2026-07-28). Pin exact versions in the adapter, and let its contract suite (7.3) gate every upgrade.
- **Not adopted, worth knowing (1.1).** Pydantic AI supports MCP task-augmented execution (SEP-1686, `prefer_tasks`), which could one day replace the kit's own job handles for runtimes that support it.

The spike's adapter (`adapter.py`, about 480 lines) follows the frozen hook semantics, but uses the sketch's types: a starting point for 7.1, not code to port as is.
