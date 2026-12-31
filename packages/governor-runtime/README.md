# governor-runtime

The reference agent runtime: the tool-use loop that runs one phase visit (ask the model, run the tools it calls, hand back the results, until it finishes or a budget runs out), and the MCP session it uses to reach the gateway. It is the default runtime of the agent-worker, and a working example of the `AgentRuntime` port for anyone writing another.

## Where it fits

A shared library in `packages/`, below the services and beside the adapters. It implements two core ports:

- `AgentRuntime` (`governor_core.ports.runtime`), with `ReferenceRuntime`.
- `ToolSession` (`governor_core.ports.tools`), with `McpToolSession`, opened by `open_mcp_session`.

It imports `governor-core` and `governor-mcp-kit` (for the job conventions) from the workspace. It runs inside the **agent-worker** container, which builds one `ReferenceRuntime` per visit. The **engine** uses `open_mcp_session` too, for its own engine-only tool calls. The runtime calls the model through a `ModelClient` adapter (such as `llm-anthropic`) pointed at the gateway's LLM listener, and calls tools over MCP streamable HTTP on the run's gateway endpoint, `/runs/<run_id>/mcp`. It holds no provider key and no signing key: its only credential is the visit's phase token.

```mermaid
flowchart LR
  E[engine] -- PhaseSpec --> W[agent-worker]
  W --> R[ReferenceRuntime]
  R -- ModelClient --> G1[gateway LLM listener]
  R -- McpToolSession --> G2[gateway MCP listener]
```

The runtime is not a security boundary. The gateway enforces tool access and the engine enforces the binding budget; the runtime's own checks (the directive, the budget breaker) only let a visit stop cleanly. See [architecture 7.7](../../docs/design/reference-architecture.md#77-agent-harness-the-reference-runtime-and-pydantic-ai) and the [codebase tour](../../docs/guides/codebase-tour.md#follow-one-run-through-the-code).

## Using it

The agent-worker selects it with `GOVERNOR_RUNTIME` (`{"kind": "reference"}`, the default) and its model with `GOVERNOR_MODEL`. The other choice is `{"kind": "pydantic-ai", ...}` ([`runtime-pydantic-ai`](../../adapters/runtime-pydantic-ai/)). See `services/agent-worker/src/governor_agent_worker/settings.py`.

The main types:

- **`governor_runtime.runtime.ReferenceRuntime(model, open_session, bus, *, success_trigger="success", max_tokens=4096, ...)`** runs a `PhaseSpec` to a `PhaseOutcome` with `await runtime.run_phase(spec, hooks)`. It:
  - sends every system section of the spec to the model unchanged, in order;
  - offers the session's listed tools plus the spec's finish tool, which it serves itself;
  - asks the visit's `PhaseHooks` at all four points (`before_model`, `after_model`, `before_tool`, `after_tool`);
  - meters turns, tool calls, cost and the deadline on a `BudgetLedger`;
  - publishes a `ToolCalled` event on `bus` for every call, with the result's `refusal_code`.

  `open_session` is a `SessionOpener`: a function from the `PhaseSpec` to an async context manager yielding a `ToolSession`. It ports GOVERNOR's `SpecialistAgent` loop without its domain logic.
- **`governor_runtime.mcp_session.open_mcp_session(url, token, *, denials, ...)`** opens a session with the visit's bearer token. It maps `target/tool` to agentgateway's wire name `<target>_<tool>` (`to_wire_name`, `from_wire_name`), polls job handles until the job finishes, and turns a gateway denial into `ToolAuthorizationError` (and a limit refusal into `ToolLimitError`). `denials` is the gateway's table of denial shapes; the services pass `AGENTGATEWAY_DENIALS` from `gateway-agentgateway`. `verify` takes a CA bundle path, and `auth` replaces the fixed bearer header.
- **`governor_runtime.token_refresh.RefreshingBearer`** is an `httpx2.Auth` (the `httpx2` package, not `httpx`) for a renewable token: it sends the current phase token and, at half its lifetime, asks the engine's refresh endpoint for a new one. The engine decides whether to renew; when it refuses, the token expires and the gateway refuses the next call. The token text never reaches a log. Pass it as `open_mcp_session(..., auth=...)`.
- **`governor_runtime.finish.finish_tool_spec(triggers)`** builds the `signal_transition` finish tool, whose `trigger` is an enum of the phase's triggers. The runtime parses a finish call with the core's `SignalTransition`, and rejects one whose trigger the phase does not declare.
- **`governor_runtime.jobs.JobPolling`** sets the poll intervals for job handles. The job convention itself (handles, statuses, the `get_job_status` tool) belongs to the MCP kit (`governor_mcp_kit.protocol`), which this module re-exports. Polling costs no model turn and does not count against the tool-call budget.

A minimal visit, as the worker wires it (`services/agent-worker/src/governor_agent_worker/wiring.py`):

```python
from contextlib import asynccontextmanager

from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS
from governor_runtime.mcp_session import open_mcp_session
from governor_runtime.runtime import ReferenceRuntime


@asynccontextmanager
async def session(spec):
    async with open_mcp_session(str(spec.mcp_url), spec.token, denials=AGENTGATEWAY_DENIALS) as s:
        yield s


runtime = ReferenceRuntime(model, session, bus)
outcome = await runtime.run_phase(spec, hooks)
```

The core's generic gates (silence, consecutive errors, invalid triggers, rejected finishes) are in `governor_core.gates`; the worker builds them, and the domain pack's gates, per visit.

## Extension points

- **Another runtime.** Write a sibling that implements `AgentRuntime` (`capabilities` and `run_phase`) and passes the testkit's `AgentLoopContract` (or `AgentRuntimeContract` for a runtime with no model loop), as [`runtime-pydantic-ai`](../../adapters/runtime-pydantic-ai/) does. Declare the `RuntimeCapability` values it supports: the worker refuses to start a runtime that cannot honour the gates (`check_runtime_supports`). Then add a settings kind and a builder to the agent-worker's `settings.py` and `wiring.py`.
- **Another gateway.** `open_mcp_session` takes the gateway's denial shapes as data (`denials`), and the wire-name mapping lives in `to_wire_name`. A different gateway needs its own denial table and, if its tool names differ, its own `ToolSession` that passes `ToolSessionContract`.
- **Behavior inside a visit** belongs in gates (`PhaseGate`, in a domain pack), not in this loop.

## Tests

```sh
uv run pytest packages/governor-runtime/tests
```

- `tests/unit/` drives the runtime with the testkit's scripted model and fake gateway, and the session over the testkit's HTTP gateway (`HttpGateway`).
- `tests/contract/` runs the `AgentLoopContract` against `ReferenceRuntime` and the `ToolSessionContract` against `McpToolSession`.

These prove the loop in process only. The real gateway and models are exercised by the compose and live layers (see [How the tests are organized](../../docs/guides/codebase-tour.md#how-the-tests-are-organized)).

## Learn more

- [Architecture 7.7, the agent harness](../../docs/design/reference-architecture.md#77-agent-harness-the-reference-runtime-and-pydantic-ai).
- [Decision record 0011](../../docs/decisions/0011-identity-and-token-refresh.md): phase tokens and refresh.
- [Decision record 0027](../../docs/decisions/0027-finish-rejection-runaway.md): rejected finish calls.
- [Decision record 0037](../../docs/decisions/0037-runtime-comparison.md): the reference runtime compared with Pydantic AI.
