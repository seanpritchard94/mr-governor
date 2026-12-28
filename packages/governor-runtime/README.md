# governor-runtime

The reference `AgentRuntime` (architecture 7.7, plan 1.5): the tool-use loop that runs one phase visit, and a `ToolSession` over MCP streamable HTTP to the per-run gateway endpoint.

- `governor_runtime.runtime.ReferenceRuntime` runs `PhaseSpec` to `PhaseOutcome`: it sends every system section unchanged, offers the listed tools plus the spec's finish tool, runs the visit's `PhaseHooks` at all four points, meters turns, tool calls, cost and the deadline on a `BudgetLedger`, and publishes a `ToolCalled` event (with the result's `refusal_code`) for every call. It ports GOVERNOR's `SpecialistAgent` loop.
- `governor_runtime.mcp_session.open_mcp_session(url, token)` opens a session on `/runs/<run_id>/mcp` with the visit's bearer token, maps `target/tool` to agentgateway's `<target>_<tool>`, polls job handles, and turns a gateway denial into `ToolAuthorizationError`.
- `governor_runtime.token_refresh.RefreshingBearer` is the session's `httpx` auth when the visit's token is renewable: it sends the current phase token and renews it through the engine's refresh endpoint at half its lifetime (plan 2.1, decision record 0011). `open_mcp_session(..., auth=...)` takes it.
- `governor_runtime.finish` builds the `signal_transition` tool, whose `trigger` is an enum of the phase's triggers.
- `governor_runtime.jobs` is a stand-in for the MCP kit's job convention (1.1).

The core's generic gates (silence, consecutive errors, invalid triggers) are in `governor_core.gates`; the worker builds them per visit.

Tests: `tests/unit/` drives the runtime with the testkit's scripted LLM and fake gateway, and the session over the testkit's HTTP gateway; `tests/contract/` runs the `AgentRuntime` and `ToolSession` suites.
