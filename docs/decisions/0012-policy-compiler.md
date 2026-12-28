# 0012. The policy compiler and the policy suite

- **Status:** accepted (subphase 2.2; the review-queue section "Phase 2.2 (policy compiler)" asks a human to confirm the judgment calls)
- **Date:** 2026-12-27
- **Builds on:** [0001](0001-spike-s1-agentgateway-mcp.md) (agentgateway v1.8.1, its CEL schema, denials and budgets)
- **Code:** `adapters/gateway-agentgateway` (the compiler and agentgateway's denial table), `apps/mrg-cli` (`mrg policy compile`, the policy suite in `tests/policy/`), `infra/agentgateway/policy/` (the compiled output)

## Context

Plan 2.2 asks for a `PolicyCompiler` adapter that turns the lifecycle's roles
and budgets into agentgateway configuration in the schema spike S1 confirmed,
covering the `deny` overlay, the binding of per-run targets to the token's
`run_id`, per-`sub` tool-call limits, and the engine and `catalog` roles; an
offline `mrg policy compile` whose output CI keeps current; and a policy
suite that runs that output in a real gateway. S1 bound runs with a rule on
each run's endpoint, written by the launcher through the admin API before the
endpoint's targets (record 0001, Consequences).

## Decision

1. **The compiled file is the authorization part of `mcp.policies`.**
   `mrg policy compile` resolves every installed domain the way the engine
   does (`resolve_domain`: goal roles expanded, the engine role given its
   control-plane and declared tools, every role checked against the domain's
   catalog), takes each role's budgets (`ResolvedLifecycle.role_budgets`),
   and writes `infra/agentgateway/policy/<domain>/mcp-policies.yaml`. It
   holds `authorization`, `mcpAuthorization` and `localRateLimit`, and
   nothing else: `jwtAuth` (issuer, audience, JWKS location), listeners and
   TLS are deployment settings, which 2.3 puts beside it. `make policy-check`
   (part of `make lint`, so of `make build` and CI) fails when a checked-in
   file differs from what the compiler produces now.
2. **The run binding is one static rule on the request path,** not a rule per
   endpoint:

   ```yaml
   authorization:
     rules:
     - require: request.path == "/runs/" + jwt.run_id + "/mcp" || (jwt.role == "catalog" && request.path == "/mcp")
   ```

   A token reaches only the endpoint its `run_id` names, and only the
   `catalog` role may use the shared `/mcp` endpoint. Measured on v1.8.1: a
   rule under `mcp.policies.authorization` applies to every endpoint,
   `request.path` excludes the query string, a trailing slash, a missing
   `run_id` and a `run_id` naming no endpoint all get HTTP 403, and an
   endpoint's own `authorization` rule cannot widen it (both must hold: an
   endpoint rule that allowed every token still left another run's token
   refused). So the binding exists before the launcher registers anything,
   and the ordering S1 needed (binding policy before targets, removal in
   reverse) is no longer what keeps an endpoint bound. The launcher may still
   add its per-endpoint rule (2.3) as a second, narrower check.
3. **Roles compile as S1 showed:** one `allow` per role (agent and engine roles
   alike), tools sorted, the `catalog` role's list-only rule, and the `deny`
   overlay as a `require` rule (an evaluation error fails it closed).
   Every interpolated name is checked against the name patterns before it is
   placed in CEL, so a widened pattern fails compilation instead of producing
   an injectable rule.
4. **Budgets.** One `localRateLimit` entry per role with a `tool_calls`
   budget, keyed by `jwt.sub`, never refilling (`8760h`), and not counting
   the MCP kit's `get_job_status`. A role that two phases share gets the
   loosest of their limits, so the gateway never refuses a call the phase's
   own budget allows. More than 64 budgeted roles (the gateway's limit) is a
   compile error. As S1 found, reloads reset these buckets: the engine's
   refresh check against `CallLog` (2.1, 2.4) stays the binding control.
5. **The policy suite** (`apps/mrg-cli/tests/policy`, `make policy-test`,
   marker `policy`) builds `infra/agentgateway` (the pinned image), and for
   each in-tree domain runs the checked-in file in one container, in front of
   stub MCP servers for two runs (every catalog tool, engine-only ones
   included) and a shared target on `/mcp`. Tokens come from the engine's own
   issuer (`identity-local`, 2.1: RS256 with a `kid`, issuer
   `https://engine:8443`, subjects `<run>/phase-<n>`, `<run>/engine`,
   `<run>/catalog`, and a `deny` claim that is always present, often empty)
   over a key store made for the test, verified against a JWKS file of its
   keys; only the no-`run_id` token, which the issuer never mints, is signed
   by hand with a second published key. It checks every role's list and call matrix
   against the resolved policy model (engine, `catalog` and an unknown role
   included), the overlay, the run binding both ways, the shared endpoint,
   and the budget (refreshed token, job-status exemption, a second visit).
   Mutations of the compiler (no run binding, the overlay as an `allow`, a
   catalog rule that also allows calls) each failed it. CI runs it on merges
   to `main`, nightly, and on pull requests that change a policy input.
6. **`AGENTGATEWAY_DENIALS` moved** from `governor_core.ports.tools` to this
   adapter. `open_mcp_session` (governor-runtime) now takes the gateway's
   denial table as a required `denials` argument, which the worker's and the
   engine's wiring pass; the testkit's fake gateway imports the table from
   the adapter. The core keeps `DenialSignature`, `RpcErrorReply` and
   `is_denial`.

## Consequences

- 2.3 loads `infra/agentgateway/policy/<domain>/mcp-policies.yaml` into the
  deployed configuration under `mcp.policies`, beside `jwtAuth`. Until then
  the compose stack's gateway is still a pass-through: nothing in this
  record is enforced in the stack yet.
- The run binding no longer depends on the launcher writing a rule first. The
  launcher's two-token readiness probe (record 0001) is still needed: the
  admin API's 200 is still not readiness.
- The shared `/mcp` endpoint is for the `catalog` role only. If Phase 4 or 6.6
  needs another role there (memory writes go through the run's endpoint,
  where memory is a shared target), the binding rule changes here.
- `mcp.tool.name in ["get_job_status"]` exempts that name on every target,
  third-party ones included. A third-party tool with that name would not be
  counted by the gateway's speed bump; the engine's refresh check still
  counts it.
- A change to any policy input (a lifecycle, a domain pack's catalog or engine
  policy, the compiler, the core's policy model or loader, the pinned
  gateway) must be recompiled (`make policy`) and run through the suite
  (`make policy-test`) before it is pushed (CLAUDE.md, Testing).
