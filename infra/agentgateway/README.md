# infra/agentgateway

The [agentgateway](https://agentgateway.dev) image and configuration for the compose stack. agentgateway is the enforcement point of mr-governor: every tool call and every model call the agent makes goes through it, and it checks each one against the phase's role before anything reaches a tool server or a model provider.

## Where it fits

This is infrastructure, not a Python project. The gateway runs as the `agentgateway` service in the [compose stack](../compose/README.md), and it is the only container that talks to both sides:

- **Callers:** the agent-worker (tool calls and model calls, with the visit's phase token) and the engine (tool calls under the domain's engine role, run registration through the admin API, and the shared `/mcp` endpoint).
- **Upstreams:** each run's tool-server containers, the shared targets (memory-service and, for research runs, `fetch`), the model providers (the [mock provider](../mock-llm/README.md), or the real ones on live runs), and guard-service, whose hooks screen content on the way through.

The gateway holds the provider keys, so no caller ever holds one. Its access log is the audit record of which tools and models a run called. The Python side of the gateway is the `gateway-agentgateway` adapter (`adapters/gateway-agentgateway`), which compiles lifecycle roles into this gateway's policy and reads its access log as the engine's call log.

### Listeners

| Listener | Port | Bound to | What it serves |
|---|---|---|---|
| `mcp` | 3443 (HTTPS) | the gateway's fixed address on the `control` network | One endpoint per run, `/runs/<run_id>/mcp`, which the engine's launcher adds and removes through the admin API. Also `/mcp`, the shared endpoint for the engine's roles (memory priming and the outbox's deliveries) and for live catalog approval. |
| `llm` | 4443 (HTTPS) | the same `control` address | Anthropic's Messages API, OpenAI's Chat Completions API and the Decisions API (`/v1/decisions`, for decision models such as Jev). |
| `decisions` | 5443 (HTTPS) | the gateway's fixed address on the `guard` network | The same LLM routes and policies, for guard-service's classifier. guard-service is not on the control network and the worker is not on the guard network, so neither reaches the other's listener. |
| `memory-decisions` | 6443 (HTTPS) | the gateway's fixed address on the `memory` network | The same LLM routes and policies, for memory-service's triage. memory-service is on neither the control nor the guard network; only the engine, the gateway and memory-service are on the memory network, so no worker or tool server reaches it. |
| admin API | Unix socket | `/gateway-admin/admin.sock` | Run registration. It has no authentication, so no network reaches it: only the engine mounts the socket's volume, and the gateway runs with umask 007 so the socket is open to its directory's group only. |
| metrics, readiness | 15020, 15021 | loopback | The health check reads `/healthz/ready` on 15021. |

Because each listener binds to one address, the gateway serves nothing on its other networks (the provider's, and each run's tool-server network). A listener added later binds to one fixed address too: the control address for the worker's traffic, or the address on the network of the one service it is for (as `decisions` and `memory-decisions` do), never a network the worker or a tool server is on.

## Using it

### What it enforces

- **Tokens.** Every MCP and LLM request needs a token the engine signed: `jwtAuth` in strict mode, issuer `https://engine:8443`, audience `mcp-gateway` on the MCP listener and `llm-gateway` on the LLM listeners, against the engine's JWKS at `https://engine:8443/.well-known/jwks.json`. The gateway trusts the stack's CA for that fetch through `SSL_CERT_FILE` (the system CAs plus the stack CA, which `init` bundles).
- **Tool access.** The domain's compiled MCP policy binds each token to its run's endpoint, allows each role only its tools (so `tools/list` shows a role only what it may call), and applies the `deny` overlay and the tool-call limits. Tool names are always `<target>_<tool>` on the wire (`prefixMode: always`), so adding a target never renames tools.
- **Model access.** The compiled LLM policy lets a token call only the models its `models` claim names, within the per-visit model-call limit. Each call is priced from `policy/model-catalog.json`, compiled from the core's model catalog, and the access log carries the model, tokens and cost to the engine.
- **Guardrails.** Model requests and answers go to guard-service's webhook, and every `tools/call` (both ways) and `tools/list` answer goes to its MCP guardrail hook (gRPC on `guard-service:9443`). Both fail closed.
- **Provider hygiene.** A provider's `set-cookie` is removed from every response.

The MCP listener's `failureMode` is `failOpen`, which is about reaching upstreams, not about authorization: a stopped memory-service fails only memory calls instead of the whole run endpoint. Token checks and the compiled rules still refuse before any target is tried.

### The files

| File | What it is |
|---|---|
| `Dockerfile` | agentgateway v1.8.1 (the release spikes S1 and S2 tested), pinned by digest, plus a static busybox for the health check, since the upstream image has no shell, curl or wget. |
| `config.yaml` | The stack's configuration template, with placeholders that `render-config.sh` fills in. |
| `render-config.sh` | Renders the deployed configuration: the control and guard addresses (`@CONTROL_IP@`, `@GUARD_IP@`), a fresh session key (`@SESSION_KEY@`), the domain's compiled MCP policy at `# @MCP_POLICIES@`, the models file at `# @LLM_MODELS@`, and the domain's compiled LLM policy at `# @LLM_POLICIES@`. Plain POSIX `sh` and `awk`. |
| `models/mock.yaml` | The LLM routes on the mock stack: `claude-*` (Anthropic's wire) and `anthropic/*` (OpenAI's wire, OpenRouter's model ids) both to `mock-llm`, with keys from `$ANTHROPIC_API_KEY` and `$OPENAI_API_KEY`. |
| `models/live.yaml` | The live routes: `claude-*` to Anthropic (`$ANTHROPIC_API_KEY`), `anthropic/*` to OpenRouter (`$OPENROUTER_API_KEY`) and `jev-1.16.0` to TypeSafe (`$TYPESAFE_API_KEY`). The gateway expands the variables when it loads the file, so the keys live only in its environment. |
| `policy/<domain>/mcp-policies.yaml` | The MCP policy compiled from the domain's `lifecycle.yaml`. **Generated.** |
| `policy/<domain>/llm-policies.yaml` | The LLM policy compiled from the lifecycle. **Generated.** |
| `policy/<domain>/mcp-guardrails.yaml` | The MCP guardrail hook's policy part, with the domain's risky tools as metadata for guard point G4. **Generated.** Not loaded yet (see below). |
| `policy/model-catalog.json` | The cost catalog, compiled from the core's model catalog. **Generated.** |

The configuration is not baked into the image. On every `up`, the compose stack's `init` service renders it into the gateway's writable configuration volume, in place, for the stack's domain (`MRG_DOMAIN`) and upstream (`MRG_LLM_UPSTREAM`: `mock`, or `live` with `live.override.yaml`). It is written in place, never replaced by rename, because every run registration is an admin API write to the same file. A fresh session key each time means the gateway never writes a generated key into it. A side effect: each `up` drops any run registered on the running gateway.

### The access log

Every listener's access log carries each token's `sub`, `jti`, `role` and `run_id`, and the MCP method and tool (`ACCESS_LOG_FIELDS` in `governor_gateway_agentgateway.access_log`). The log is exported over OTLP/HTTP to the engine's `POST /v1/logs`, authenticated with a key that `init` writes into the admin socket's volume (`/gateway-admin/access-log.key`), which only the gateway and the engine can read. Spans go to Phoenix.

## Extension points

- **Change what a role may call:** edit the domain's `lifecycle.yaml`, then run `make policy` and commit `policy/`. Never edit the generated files by hand. `make policy-check` (part of `make build`) fails while they are stale.
- **Add or reroute a model:** edit `models/mock.yaml` or `models/live.yaml`. A model must also be in the core's model catalog, which prices it, and the engine must bind a tier to it (`GOVERNOR_MODELS` in `infra/compose/compose.yaml`).
- **Add a shared target** (a long-lived MCP server, such as a third-party one): add it under `mcp.targets` here if the engine's shared endpoint should list it, and to the launcher's `shared_targets` in the engine's `GOVERNOR_LAUNCHER` setting so runs get it. [`infra/mcp-fetch`](../mcp-fetch/README.md) is the worked example, including a brokered key the engine never reads.
- **Turn on G4 for risky tools:** the compiled `mcp-guardrails.yaml` files carry each domain's risky-tool marks, but the stack's hook sends a fixed `risky: "false"` instead, because the stack has no G4 chain and guard-service would refuse every marked call (review queue, "Merge steward: 6.7 on 6.4"). Loading them needs a G4 chain in guard-service first, and each file is only the policy part: the deployment adds `kind`, `host` and `backendTLS` ([record 0047](../../docs/decisions/0047-risky-tool-marks.md)).
- **Swap the gateway** for another product: the core reaches the gateway through two ports, `PolicyCompiler` (`governor.policy_compiler`) and `CallLog` (`governor.call_log`), which the `gateway-agentgateway` adapter implements as `agentgateway`. A different gateway needs a sibling adapter for both, plus its own configuration and launcher registration (the Docker launcher's `gateway` options are agentgateway's admin API).

## Tests

- `uv run pytest infra/tests/test_gateway_config.py`: renders the configuration for both domains and both upstreams and checks it (token checks, the compiled policies, listener addresses, the access-log export, cookie removal, pricing, routes) and that bad inputs are refused. No Docker.
- `make policy-test`: the compiled policy in this image, in front of stub targets for two runs (`apps/mrg-cli/tests/policy`). Needs Docker. Run it before pushing any change to a policy input.
- `make stack-test`: the compose tests (`apps/mrg-cli/tests/compose`) drive runs through the real gateway, including the network isolation checks.

## Learn more

- Decision records [0001](../../docs/decisions/0001-spike-s1-agentgateway-mcp.md) (MCP spike), [0002](../../docs/decisions/0002-spike-s2-agentgateway-llm.md) (LLM spike), [0012](../../docs/decisions/0012-network-isolation.md) (network isolation), [0014](../../docs/decisions/0014-policy-compiler.md) (the policy compiler), [0018](../../docs/decisions/0018-gateway-enforcement.md) (enforcement), [0024](../../docs/decisions/0024-llm-listener.md) (the LLM listener), [0033](../../docs/decisions/0033-guard-service.md) (guard-service and its hooks), [0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md) (the decisions listener), [0048](../../docs/decisions/0048-memory-decisions-listener.md) (the memory-decisions listener) and [0047](../../docs/decisions/0047-risky-tool-marks.md) (risky-tool marks)
- [Reference architecture](../../docs/design/reference-architecture.md), sections 6 (ports) and 7.6 (guardrails)
