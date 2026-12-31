# governor-testkit

Test support for mr-governor: a contract suite for every port, plus the fakes you need to test against the engine, the gateway and the model without a network or a paid call. If you write an adapter, a domain pack or a service, your tests start here.

## Where it fits

A shared library in `packages/`, used by tests only. A service, adapter or domain may depend on it from a dev dependency group only, never from `[project] dependencies`, and import-linter forbids importing it from any project's `src/`. One exception runs it outside a test: the compose stack's [mock model provider](../../infra/mock-llm/) image serves `governor_testkit.mock_llm`, so the stack spends nothing by default.

It imports `governor-core`, `governor-mcp-kit` and `governor-gateway-agentgateway` (the fake gateway reproduces agentgateway's denial shapes).

## Using it

Add it to a project's dev group, and as a workspace source:

```toml
[dependency-groups]
dev = ["governor-testkit"]

[tool.uv.sources]
governor-testkit = { workspace = true }
```

### Contract suites

A contract suite is the shared test of a port: passing it is the definition of a correct adapter. Each suite is a base class with fixtures for you to override. Its name does not start with `Test`, so importing it runs nothing; your subclass, whose name does, is what pytest collects. `governor_testkit.contracts.CONTRACTS` maps each port's name to its suite.

| Port | Suite (`governor_testkit.contracts`) | Fixtures to override |
|---|---|---|
| `agent_runtime` | `runtime.AgentLoopContract` (a runtime with a model loop), `runtime.AgentRuntimeContract` | `build_runtime`; `runtime` |
| `model` | `model.ModelClientContract` | `text_client`, `tool_client`, `failing_client` |
| `tool_session` | `tools.ToolSessionContract` | `open_session` |
| `tool_server_launcher` | `launcher.ToolServerLauncherContract` | `launcher` |
| `run_store` | `run_store.RunStoreContract` | `run_store` |
| `credential_issuer` | `credentials.CredentialIssuerContract` | `issuer` |
| `policy_compiler` | `policy_compiler.PolicyCompilerContract` | `compiler` |
| `call_log` | `call_log.CallLogContract` | `make_call_log` |
| `decisions` | `decisions.DecisionClientContract` | `decision_client` |
| `memory` | `memory.MemoryStoreContract`; `memory.RefusingMemoryStoreContract` for a store that refuses writes; mix in `memory.MemoryExportContract` for a store that can export | `memory_store` |
| `guard` | `guard.GuardContract` | `guard` |
| `monitor` | `monitor.MonitorContract` | `monitor` |
| `domain` | `domain.DomainPackContract` | `domain_pack`, `tool_catalog`, `control_plane` |

Three more suites cover parts that are not registry ports, so they are not in `CONTRACTS`:

- `tool_server.KitToolServerContract` (fixtures `kit`, `fenced_call`): every MCP server built on the kit.
- `outbox.MemoryOutboxContract` (fixtures `outbox`, and `reopen` for a durable one): the engine's memory outbox.
- `telemetry.OutcomeTelemetryContract` (fixtures `outcome_telemetry`, `outcomes`): a domain's run-span attributes.

A real example, from [`adapters/memory-fs`](../../adapters/memory-fs/) (`tests/contract/test_memory_store_contract.py`):

```python
from pathlib import Path

import pytest

from governor_core.ports.memory import MemoryStore
from governor_memory_fs import FsMemoryStore
from governor_testkit.contracts.memory import MemoryExportContract, MemoryStoreContract


class TestFsMemoryStore(MemoryStoreContract, MemoryExportContract):
    @pytest.fixture
    def memory_store(self, tmp_path: Path) -> MemoryStore:
        return FsMemoryStore(tmp_path)
```

That is the whole file: the suite supplies the tests (writes are stored, the same idempotency key returns the first id, search stays in its scope and returns at most `k`, export hands over every item oldest first).

Put the module in the project's `tests/contract/`. The root `conftest.py` marks every test there `contract`; `make test` runs those in their own pass after the unit tests, and fails for any project under `adapters/` or `domains/` that has none (`scripts/workspace.py contract-suites`).

### Fakes and helpers

| Module | What it gives you |
|--------|-------------------|
| `governor_testkit.gateway` | `FakeGateway`: an in-process MCP gateway that enforces the policy model (roles, the `deny` overlay, the `catalog` role, run binding) with agentgateway's denial shapes, serves real MCP servers through the MCP SDK with every message put through JSON, polls job handles, and logs every call to a `FakeCallLog`. `gateway.agreement` holds the authorization cases the fake and the real gateway both run, to show they agree. |
| `governor_testkit.gateway.http` | `HttpGateway`, the fake gateway served over HTTP in agentgateway's shape, and `serve_asgi` for any ASGI app on an ephemeral port. |
| `governor_testkit.sample_server` | A tiny MCP server (`echo`, `fail`, `secret`, the job tool `slow` and its `get_job_status`) for the `ToolSession` contract. |
| `governor_testkit.scripted_llm` | `ScriptedModelClient`: canned completions in the canonical format (`say`, `call`, `finish`), checked against the tools each request offers, so a script that calls a tool the gateway never listed fails loudly. |
| `governor_testkit.scripted_runtime` | `ScriptedRuntime`: an `AgentRuntime` that replays each phase's scripted visits, in order, on a real runtime around a `ScriptedModelClient`, with a log of what each visit was sent. It is the parity suite's harness. |
| `governor_testkit.mock_llm` | A mock model provider on both wire protocols (Anthropic Messages at `POST /v1/messages`, OpenAI Chat Completions at `POST /v1/chat/completions`), answering from a script. It checks that the gateway attached the provider key and that the worker's token did not leak through. `serve_provider` runs it in process for adapter tests. |
| `governor_testkit.engine` | The engine's ports wired to the fake gateway: `GatewayLauncher` (mounts a run's servers, from a sync or async factory), `GatewaySessions`, `GatewayDispatcher` and the stand-in `ledger_server`. |
| `governor_testkit.catalog` | Pinned tool catalogs for in-process servers: `ApprovingCatalog` and `approve_kits`, which approve servers as `mrg catalog approve` does. |
| `governor_testkit.credentials` | `FakeCredentialIssuer`, whose tokens the fake gateway reads, so a test can run the real mint-then-call path. |
| `governor_testkit.decisions` | `ScriptedDecisionClient`: answers by question name, checked against each question's kind and options. |
| `governor_testkit.guards` | `AllowingGuard`: allows every item and records it. Guard ports have no off mode, so a test that is not about a guard injects it explicitly. |
| `governor_testkit.monitor` | `InMemoryMonitor`, ported from GOVERNOR, with `inject` writing a `traceparent` and `attach` continuing one (`RecordedSpan.remote_parent_id`). |
| `governor_testkit.events` | `EventSink`: records every event published on an `EventBus`. |
| `governor_testkit.stores` | `FakeRunStore` (write log, failure injection, a read-only view) and `FakeCallLog` (spend by subject). |
| `governor_testkit.memory` | `InMemoryMemoryStore`, a memory store that stores (the core's `NullMemoryStore` refuses writes). |
| `governor_testkit.memory_service` | `FakeMemoryService`: a stand-in memory-service (`recall_memory`, `remember`) to mount on the fake gateway. |
| `governor_testkit.models` | `stub_model_catalog`, a model catalog that prices made-up model ids. |

Prefer these fakes to private stubs of your own, so every test exercises the same behavior.

## Extension points

- **A new port** needs a new suite here: a base class in `governor_testkit.contracts`, an entry in `CONTRACTS`, and a run against the core's stand-in in `tests/contract/test_core_adapters.py` (the core cannot import the testkit, so its stand-ins are tested here).
- **A new fake** belongs here when more than one project needs it. Keep it faithful to the real component it stands in for: the fake gateway's agreement cases are the model.

## Tests

```sh
uv run pytest packages/governor-testkit/tests
```

- `tests/unit/` tests the fakes themselves (the fake gateway, the scripted model and runtime, the mock provider).
- `tests/contract/` runs every suite against the core's null and stub adapters (`test_core_adapters.py`), and some suites against the testkit's own fakes.

## Learn more

- [Contributing: adding a package](../../docs/contributing.md#adding-a-package), on where contract tests go.
- [How the tests are organized](../../docs/guides/codebase-tour.md#how-the-tests-are-organized).
- [Decision record 0010](../../docs/decisions/0010-parity-suite.md) (the parity suite) and [0013](../../docs/decisions/0013-mock-provider.md) (the mock provider).
- The choices behind the testkit are in the [review queue](../../docs/decisions/review-queue.md), under "Phase 0.6".
