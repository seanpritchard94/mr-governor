# governor-gateway-agentgateway

mr-governor's adapter for agentgateway v1.8.1, the MCP gateway (architecture 7.1, plan 2.2, decision records [0001](../../docs/decisions/0001-spike-s1-agentgateway-mcp.md) and [0014](../../docs/decisions/0014-policy-compiler.md)).

- **`AgentgatewayPolicyCompiler`** (the `PolicyCompiler` port, entry point `governor.policy_compiler` `agentgateway`) compiles a resolved `PolicyModel` and each role's budgets into one file, `mcp-policies.yaml`: the authorization part of the MCP listener's `mcp.policies` block.
  - `authorization`: the run binding, a static rule that keeps a token on `/runs/<its run_id>/mcp` and lets only the `catalog` role use the shared `/mcp`.
  - `mcpAuthorization`: one `allow` rule per role (agent and engine), the `catalog` role's list-only rule, and the `deny` overlay as a `require` rule.
  - `localRateLimit`: one entry per role with a `tool_calls` budget, keyed by `jwt.sub`, never refilling, not counting `get_job_status`. A speed bump: reloads reset it (record 0001).
- **The access log** (`governor_gateway_agentgateway.access_log`, plan 2.3, [record 0017](../../docs/decisions/0017-gateway-enforcement.md)): `ACCESS_LOG_FIELDS`, the CEL fields the deployed config adds to each entry (the token's `sub`, `jti`, `role` and `run_id`, the MCP method and the qualified tool); `decode_export`, which reads the gateway's OTLP/HTTP log export (protobuf); and `call_record`, which turns a `tools/call` entry into the core's `CallRecord` (`denied` for an authorization refusal, `error` for any other failure, nothing for a call the tool-call limit stopped, which the gateway logs with no tool). The engine's `POST /v1/logs` uses them to fill its call log.
- **`AGENTGATEWAY_DENIALS`**: the gateway's denial shapes on the wire, for `governor_core.ports.tools.is_denial`. The worker's and engine's wiring pass it to `open_mcp_session`; the testkit's fake gateway uses it too.

`mrg policy compile` (in `apps/mrg-cli`) runs the compiler for every installed domain and writes `infra/agentgateway/policy/<domain>/`; `make policy-check` fails the build when that output is stale. The policy suite (`make policy-test`, in `apps/mrg-cli/tests/policy`) runs the checked-in output in a real agentgateway container.

Tests: `tests/unit/` (the compiled shape, the denial table, the access log against exports shaped as v1.8.1 sends them) and `tests/contract/` (the `PolicyCompiler` contract suite).
