# Spike S3: Pydantic AI

Throwaway code. It answers plan 0.2's S3 question: can every `PhaseHooks` point and every `PhaseSpec` field (architecture 7.7) map onto a real Pydantic AI API? The answer and its consequences are in [decision record 0003](../../docs/decisions/0003-spike-s3-pydantic-ai.md).

Everything runs against a scripted model (`FunctionModel`) or a fake Anthropic endpoint. No provider key is used.

## Versions

Pinned in `pyproject.toml` and `uv.lock`: `pydantic-ai-slim` 2.84.0 (released 2026-12-23), `mcp` 2.4.1, `fastmcp-slim` 4.2.11 (Pydantic AI's MCP client), `anthropic` 2.25.0, `httpx2` 2.18.2, OpenTelemetry 1.46.2. Python 3.14 (the tests also passed on 3.12 before the project moved to 3.14).

## Layout

| File | What it is |
|------|------------|
| `port.py` | A sketch of the port: `PhaseSpec`, `PhaseGate` with its four hook points, `Continue`, `Inject`, `Exit`, `PhaseOutcome`. Written before 0.4 froze `governor_core.hooks`; record 0003 lists where the frozen types differ. |
| `adapter.py` | A small Pydantic AI runtime adapter: the gate chain as one capability, job polling around MCP calls, budgets, catalog cost, trace propagation, denial detection. |
| `fake_gateway.py` | One ASGI app standing in for agentgateway: an MCP server over streamable HTTP behind a bearer-token check that answers 401 and 403, plus a fake Anthropic Messages endpoint (JSON and SSE) that records every request. |
| `test_01_mcp_toolset.py` | MCP over streamable HTTP with an auth header; denials; structured content; job polling. |
| `test_02_phase_hooks.py` | Each hook point returning `Continue`, `Inject` and `Exit`; forced exit two ways. |
| `test_03_budgets.py` | Turn, tool-call and cost limits; the deadline; cancellation from the engine; per-call usage. |
| `test_04_llm_wire.py` | What reaches the LLM listener: system text (for G1), the token header, provider usage, cache markers, client retries. |
| `test_05_tracing.py` | `traceparent` on every request to both listeners, and span nesting under the engine's phase span. |
| `test_06_phase_spec.py` | One visit that uses every `PhaseSpec` field. |

## Run it

```bash
cd spikes/s3-pydantic-ai
uv sync
uv run pytest -q        # 41 tests, about 6 seconds
```

The project is standalone: it is not a member of the repository's uv workspace, and the repository's mypy, pytest and import-linter runs exclude `spikes/`. Like spike S4, it departs on purpose from CLAUDE.md's rules for workspace code (dicts at boundaries, tests outside the main suite); see review queue, Spike S4, item 10.

## The mapping, as tested

| Port | Pydantic AI 2.84 | Test |
|------|------------------|------|
| Prompt sections | `Agent(instructions=[...])`. Joined with a blank line into one system block, byte for byte, re-sent on every request, not stored in the history | `test_04` |
| MCP gateway URL and phase token | `MCPToolset(url, headers={"Authorization": ...})`, or a shared `httpx2.AsyncClient` with the header (`headers` and `http_client` are exclusive). `headers` can also be a function of the run context | `test_01` |
| Model tier | `AnthropicModel(<model id for the tier>, provider=AnthropicProvider(anthropic_client=AsyncAnthropic(base_url=<LLM listener>, auth_token=<phase token>, http_client=...)))` | `test_06` |
| Turn budget | `UsageLimits(request_limit=...)` | `test_03` |
| Tool-call budget | `UsageLimits(tool_calls_limit=...)`. Job-status polls made inside the wrapper do not count | `test_01`, `test_03` |
| Cost budget | `UsageLimits(cost_limit=...)`, which binds on `response.usage.cost`; the adapter writes the catalog price there in `after_model_request` | `test_03` |
| Deadline | `agent.run(timeout=...)`, raising `RunTimedOut` with the history kept | `test_03` |
| Cancel (`DELETE /phase-runs/{id}`) | `agent.run(cancellation_token=...)`, raising `RunCancelled` with usage and history kept | `test_03` |
| Span context | `context.attach(propagate.extract(carrier))` around the run | `test_05` |
| Finish tool schema | `output_type=ToolOutput(StructuredDict(schema, name="signal_transition"), ...)`; the schema reaches the model unchanged | `test_06` |
| `before_model` | `AbstractCapability.before_model_request`. Inject: `ctx.enqueue(text)` (lands in the request being prepared). Exit: `ctx.cancel()` and `raise SkipModelRequest(<empty response>)`, so no call is made; or skip with a synthesized `signal_transition` call | `test_02` |
| `after_model` | `after_model_request(response)`. Inject: `ctx.enqueue`. Exit: `ctx.cancel()` | `test_02` |
| `before_tool` | `before_tool_execute`. Inject: the call still runs (`governor_core.hooks`), and the adapter adds the message after its result, as for `after_tool`. (Refusing the call, with `raise SkipToolExecution(message)`, also works.) Exit: `ctx.cancel()` and skip. For `signal_transition`, which is an output tool, `before_output_validate`, where Inject is `ModelRetry(message)` | `test_02` |
| `after_tool` | `after_tool_execute(result)`. Inject: `ctx.enqueue(text)`, which goes right after that call's tool result in the same user turn, as GOVERNOR does. Exit: `ctx.cancel()` | `test_02` |
| Wrapping a tool call (job polling) | `MCPToolset(process_tool_call=...)` | `test_01` |
| Per-call usage | `ModelResponse.usage` (`RequestUsage`), also seen by `after_model_request` | `test_03`, `test_04` |
| Trace propagation | An `httpx2` request hook calling `propagate.inject`, or `HTTPX2ClientInstrumentor.instrument_client`, on the shared client | `test_05` |

## Findings that matter outside this spike

1. **Structured content replaces text for the model.** When an MCP result has structured content and only text blocks, Pydantic AI hands the model the structured content, not the text. The reference runtime (like GOVERNOR) hands it the text. So the kit's structured content should carry the human-readable message too.
2. **A 403 loses its status in the MCP client** unless the body is a JSON-RPC error. With a JSON-RPC body the error code survives; otherwise the SDK reports a generic `-32603 "Server returned an error response"`. An `httpx2` response hook on the shared client can see the 403 either way (shown in `adapter.py`).
3. **Pydantic AI writes model-facing text of its own:** notes on text that looks like a framework frame (in a mid-conversation system-role turn, naming the tool), retry prompts such as "Please include your response in a tool call.", and validation feedback. The engine does not write or register this text, so G1 would screen it as untrusted.
4. **Trace context:** the Anthropic SDK sends `traceparent` itself. The MCP client does not send the header; it puts the context in each request's `params._meta.traceparent`. The adapter's request hook adds the header.
5. **Outbound call:** Pydantic AI fetches `https://info.pydantic.dev/versions.json` daily unless `PYDANTIC_AI_NO_VERSION_CHECK=1`. The worker image must set it.
6. **Retry budgets:** Pydantic AI allows one output retry by default, so a text-only answer ends the run before a silence gate can count. The adapter sets the retry budgets above the gates' limits and maps `OutputRetriesExceeded` and `ToolRetriesExceeded` to a budget exit.
7. **`input_tokens` includes cache reads and writes** (Pydantic AI normalizes Anthropic's split), so cost code must subtract them.
8. **The Anthropic SDK retries by itself.** A plain `AsyncAnthropic` client resends a call that got 408, 409, 429 or 5xx, twice by default. LLM retries belong to the gateway, so the adapter sets `max_retries=0` and ends the visit on a model error.
