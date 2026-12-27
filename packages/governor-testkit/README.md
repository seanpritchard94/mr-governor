# governor-testkit

Test support for mr-governor (plan 0.6). Only tests import it: a service or adapter may depend on it from a dev dependency group only, and import-linter forbids importing it from any package's `src/`.

| Module | What it gives you |
|--------|-------------------|
| `governor_testkit.contracts` | A contract suite for every port, as base classes with fixtures to override. `CONTRACTS` maps each port's name to its suite. An adapter subclasses its suite in `tests/contract/` (see `docs/contributing.md`). |
| `governor_testkit.gateway` | `FakeGateway`: an in-process MCP gateway that enforces the policy model (roles, the `deny` overlay, the `catalog` role, run binding) with agentgateway's denial shapes, serves real MCP servers through the MCP SDK with every message put through JSON, polls job handles, and logs every call to a `FakeCallLog`. |
| `governor_testkit.sample_server` | A tiny MCP server (`echo`, `fail`, `secret`, a job tool and its status tool) for the `ToolSession` contract. |
| `governor_testkit.scripted_llm` | `ScriptedModelClient`: canned completions in the canonical format (`say`, `call`, `finish`), checked against the tools each request offers. |
| `governor_testkit.decisions` | `ScriptedDecisionClient`: answers by question name, checked against each question's kind and options. |
| `governor_testkit.monitor` | `InMemoryMonitor`, ported from GOVERNOR, with `inject` writing a `traceparent`. |
| `governor_testkit.events` | `EventSink`: records every event published on an `EventBus`. |
| `governor_testkit.stores` | `FakeRunStore` (write log, failure injection, a read-only view) and `FakeCallLog` (spend by subject). |
| `governor_testkit.credentials` | `FakeCredentialIssuer`, whose tokens the fake gateway reads, so a test can run the real mint-then-call path. |
| `governor_testkit.memory` | `InMemoryMemoryStore`, a memory store that stores. |

The decisions behind these choices are in `docs/decisions/review-queue.md`, under "Phase 0.6".
