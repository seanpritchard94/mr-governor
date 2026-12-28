# governor-testkit

Test support for mr-governor (plan 0.6). Only tests import it: a service or adapter may depend on it from a dev dependency group only, and import-linter forbids importing it from any package's `src/`.

| Module | What it gives you |
|--------|-------------------|
| `governor_testkit.contracts` | A contract suite for every port, as base classes with fixtures to override. `CONTRACTS` maps each port's name to its suite. An adapter subclasses its suite in `tests/contract/` (see `docs/contributing.md`). |
| `governor_testkit.gateway` | `FakeGateway`: an in-process MCP gateway that enforces the policy model (roles, the `deny` overlay, the `catalog` role, run binding) with agentgateway's denial shapes, serves real MCP servers through the MCP SDK with every message put through JSON, polls job handles, and logs every call to a `FakeCallLog`. |
| `governor_testkit.sample_server` | A tiny MCP server (`echo`, `fail`, `secret`, a job tool and its status tool) for the `ToolSession` contract. |
| `governor_testkit.scripted_llm` | `ScriptedModelClient`: canned completions in the canonical format (`say`, `call`, `finish`), checked against the tools each request offers. |
| `governor_testkit.scripted_runtime` | `ScriptedRuntime`: an `AgentRuntime` that replays each phase's scripted visits, in order, on a real runtime around a `ScriptedModelClient`, with a log of what each visit was sent (the parity suite's harness, plan 1.8). |
| `governor_testkit.engine` | The engine's ports wired to the fake gateway: `GatewayLauncher` (mounts a run's servers, from a sync or async factory), `GatewaySessions`, `GatewayDispatcher` and the stand-in `ledger_server`. |
| `governor_testkit.gateway.http` | `HttpGateway`, the fake gateway served over HTTP in agentgateway's shape, and `serve_asgi` for any ASGI app on an ephemeral port. |
| `governor_testkit.decisions` | `ScriptedDecisionClient`: answers by question name, checked against each question's kind and options. |
| `governor_testkit.guards` | `AllowingGuard`: allows every item and records it. Guard ports have no off mode, so a test that is not about a guard point injects it explicitly (plan 6.5). |
| `governor_testkit.monitor` | `InMemoryMonitor`, ported from GOVERNOR, with `inject` writing a `traceparent` and `attach` continuing one (`RecordedSpan.remote_parent_id`). |
| `governor_testkit.events` | `EventSink`: records every event published on an `EventBus`. |
| `governor_testkit.stores` | `FakeRunStore` (write log, failure injection, a read-only view) and `FakeCallLog` (spend by subject). |
| `governor_testkit.credentials` | `FakeCredentialIssuer`, whose tokens the fake gateway reads, so a test can run the real mint-then-call path. |
| `governor_testkit.memory` | `InMemoryMemoryStore`, a memory store that stores. |

The decisions behind these choices are in `docs/decisions/review-queue.md`, under "Phase 0.6".
