# governor-gateway-agentgateway

Everything mr-governor needs to know about [agentgateway](https://agentgateway.dev) (pinned at v1.8.1), the gateway every tool and model call passes through. It turns a domain's lifecycle roles into agentgateway policy files, and it reads the gateway's access log back as the record of what each run actually called.

## Where it fits

This is an adapter that implements two ports:

- **`PolicyCompiler`** (`governor_core.ports.policy_compiler`), used offline by `mrg policy compile` in [`apps/mrg-cli`](../../apps/mrg-cli/). The output is checked in under `infra/agentgateway/policy/<domain>/`, and [`infra/agentgateway`](../../infra/agentgateway/) inserts it into the gateway's configuration.
- **`CallLog`** (`governor_core.ports.call_log`), used by the **engine** container. The gateway exports its access log to the engine's `POST /v1/logs`, and this adapter turns each entry into a `CallRecord`. The engine's token refresh check and each run's audit read those records.

It also provides `AGENTGATEWAY_DENIALS` and `AGENTGATEWAY_MODEL_LIMIT`, the shapes of the gateway's refusals, which the engine's and the agent-worker's composition roots pass to their MCP sessions and model client.

This is where the project's central rule lives: tool access is enforced at the gateway, from policy compiled out of the lifecycle, so the worker is never trusted. See [architecture section 7.1](../../docs/design/reference-architecture.md#71-identity-and-tool-access-at-the-mcp-gateway) and the [codebase tour](../../docs/guides/codebase-tour.md#where-to-find-things).

```mermaid
flowchart LR
  L["domain lifecycle.yaml<br/>(roles, budgets)"] --> C["AgentgatewayPolicyCompiler<br/>(mrg policy compile)"]
  C --> P["infra/agentgateway/policy/&lt;domain&gt;/"]
  P --> G["agentgateway"]
  G -- "OTLP access log" --> E["engine POST /v1/logs"]
  E --> CL["AccessLogCallLog"]
  CL --> A["refresh check, audit"]
```

## Using it

### Compiling policy

Entry point: group `governor.policy_compiler`, name `agentgateway` (`governor_gateway_agentgateway.loader:load`). It takes no options, since the gateway version is pinned. `mrg policy compile` uses `AgentgatewayPolicyCompiler` directly.

```
uv run mrg policy compile                    # every installed domain
uv run mrg policy compile --domain example
make policy                                  # the same, for every domain
make policy-check                            # fail if the checked-in files are stale
```

Never edit the compiled files by hand. Change the lifecycle and recompile.

`AgentgatewayPolicyCompiler.compile` takes a resolved `PolicyModel` and each role's budgets and writes three files per domain:

- **`mcp-policies.yaml`**, the MCP listener's `mcp.policies` block:
  - `authorization`: the run binding. A token may use only `/runs/<its run_id>/mcp`, and only the `catalog` role and the domain's engine roles may use the shared `/mcp` endpoint (where the engine primes and delivers memories).
  - `mcpAuthorization`: one `allow` rule per role (agent and engine), the `catalog` role's list-only rule, and the deny overlay as a `require` rule.
  - `localRateLimit`: one entry per role with a `tool_calls` budget, keyed by `jwt.sub`, never refilling, and not counting the job-status tool. It is a speed bump, not the budget: a gateway reload resets it.
- **`llm-policies.yaml`**, the LLM listener's `llm.policies`: an `authorization` rule that requires the requested model to be in the token's `models` claim and, when every agent role has a `turns` budget, one never-refilling request limit at the loosest of them, keyed by the phase visit's `sub` (else the token's `jti`).
- **`mcp-guardrails.yaml`**, the policy part of the `mcpGuardrails` remote processor (a deployment adds `kind`, `host` and `backendTLS` to load it, [record 0047](../../docs/decisions/0047-risky-tool-marks.md)): `methods` (`tools/call: full`), `failureMode: failClosed`, and the metadata the gateway sends guard-service with each call: `sub`, `tool` (the qualified `target/tool`) and `risky`, true exactly for the tools the domain marks risky. The compose stack's gateway does not load this file yet: its hook sends a fixed `risky: "false"`, because the stack has no G4 chain and every marked call would be refused (see the comment in `infra/agentgateway/config.yaml` and the review queue).

`compile_cost_catalog` writes the core's model catalog as agentgateway's `modelCatalog` file (`infra/agentgateway/policy/model-catalog.json`), keyed by agentgateway's provider names (`GATEWAY_PROVIDERS`), with a context tier per model so long-context prices match the core's.

### Reading the access log

Entry point: group `governor.call_log`, name `agentgateway` (`governor_gateway_agentgateway.call_log_loader:load`). One option:

| Option | Default | Meaning |
|---|---|---|
| `path` | none | A JSON-lines file the records are kept in, read back at start. Without it, records live in memory only. Its directory must exist, or the engine does not start (the call log fails closed). |

The engine selects it with `GOVERNOR_CALL_LOG`, and needs `GOVERNOR_ACCESS_LOG_KEY_FILE` (the key the gateway's export presents) to serve `POST /v1/logs`. The compose stack sets:

```
GOVERNOR_CALL_LOG='{"adapter": "agentgateway", "options": {"path": "/call-log/calls.jsonl"}}'
```

The pieces in `governor_gateway_agentgateway.access_log`:

- `ACCESS_LOG_FIELDS`: the CEL fields the deployed configuration adds to each entry (the token's `sub`, `jti`, `role` and `run_id`, the MCP method and the qualified tool).
- `decode_export`: reads the gateway's OTLP/HTTP log export (protobuf).
- `call_record`: turns a `tools/call` entry, or a request on an LLM listener, into a `CallRecord`. A model call becomes a `model` record with the gateway's usage and cost. Status is `denied` for an authorization refusal, `limited` (naming no tool) for a call a rate limit stopped, and `error` for any other failure.

`AccessLogCallLog` returns the records by token `sub`, oldest first. A retried export is counted once: a record's identity is its `sub`, `jti`, tool or model, status and timestamp.

### Refusal shapes

`AGENTGATEWAY_DENIALS` describes how the gateway refuses on the wire: its JSON-RPC denials (for `governor_core.ports.tools.is_denial`) and its over-limit result (HTTP 200 with an error result starting `rate limit exceeded` and `x-ratelimit-remaining: 0`, for `is_limit_refusal`, which the session raises as `ToolLimitError`). `AGENTGATEWAY_MODEL_LIMIT` is the LLM listener's over-limit reply. The testkit's fake gateway uses the same shapes.

## Extension points

This package implements `PolicyCompiler` and `CallLog`, and passes `PolicyCompilerContract` (`governor_testkit.contracts.policy_compiler`) and `CallLogContract` (`governor_testkit.contracts.call_log`).

To put a different gateway in front of mr-governor, write a sibling adapter (for example `adapters/gateway-<vendor>`) that:

1. compiles the same `PolicyModel` and budgets into that gateway's configuration, and passes `PolicyCompilerContract`, publishing it under `governor.policy_compiler`;
2. reads that gateway's access log into `CallRecord`s, passes `CallLogContract`, and publishes it under `governor.call_log`;
3. describes that gateway's refusal shapes the way `denials.py` does.

You would also need to change what names the concrete pieces today: `mrg policy compile` (`apps/mrg-cli/src/governor_mrg_cli/policy.py`), the engine's access-log endpoint, the worker's and engine's `wiring.py`, and the deployment in `infra/agentgateway`. The policy suite is the real proof that a compiled policy enforces what the roles say.

## Tests

```
uv run pytest adapters/gateway-agentgateway
make policy-test     # needs Docker: the checked-in policy in a real agentgateway container
```

- `tests/unit/`: the compiled shape, the cost catalog, the denial table, the access log against exports shaped as v1.8.1 sends them, and the call log's deduplication and file.
- `tests/contract/`: the `PolicyCompiler` and `CallLog` contract suites.
- The policy suite lives in `apps/mrg-cli/tests/policy`. Run it before pushing any change to a policy input.

## Learn more

- [Decision record 0001](../../docs/decisions/0001-spike-s1-agentgateway-mcp.md): spike S1, agentgateway as the MCP gateway.
- [Decision record 0014](../../docs/decisions/0014-policy-compiler.md): the policy compiler.
- [Decision record 0018](../../docs/decisions/0018-gateway-enforcement.md): gateway enforcement and the access log.
- [Decision record 0019](../../docs/decisions/0019-worker-engine-audit.md): the call log and the audit.
- [Decision record 0024](../../docs/decisions/0024-llm-listener.md): the LLM listener's policy and the cost catalog.
- [Decision record 0047](../../docs/decisions/0047-risky-tool-marks.md): risky tool marks.
