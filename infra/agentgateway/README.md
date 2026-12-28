# infra/agentgateway

agentgateway for the compose stack (plan 1.7): v1.8.1, the release spikes S1 and S2 tested, pinned by digest, plus a static busybox for the health check (`/healthz/ready` on the readiness port).

`config.yaml` is Phase 1's pass-through configuration:

- **MCP on 3443** (HTTPS): one endpoint per run, `/runs/<run_id>/mcp`, which the engine's launcher registers and removes through the admin API (decision record 0001), with `prefixMode: always`. Backend TLS for each launched tool server comes from the launcher's `target_policies` (`backendTLS` with the development CA and the fixed name `tool-server.mrg.internal`).
- **LLM on 4443** (HTTPS): every `claude-*` model goes to the `anthropic` provider at `baseUrl` (the mock in compose) with `apiKey: $ANTHROPIC_API_KEY`, which the gateway expands from its own environment when it loads the file. The worker sends no key.
- **No authentication or authorization** yet: 2.3 adds `jwtAuth` and the compiled rules.
- **Where it listens** (2.5, [record 0012](../../docs/decisions/0012-network-isolation.md)): the MCP and LLM listeners bind to the gateway's fixed address on the compose `control` network (`bindAddress`, filled in by `init`), so it serves nothing on its other networks; metrics and readiness are on loopback; the admin API, which has no authentication, is a Unix socket (`/gateway-admin/admin.sock`) in a volume only the engine shares. The image runs the gateway with umask 007 so that socket is open to its directory's group only. A listener added later must bind to the control address too.

`policy/<domain>/mcp-policies.yaml` is the gateway policy compiled from each domain's lifecycle (`make policy`, plan 2.2, decision record 0014): the run binding, every role's rules, the `deny` overlay and the tool-call limits, to go under `mcp.policies` beside `jwtAuth`. It is generated: edit the lifecycle and run `make policy`, never the file. `make policy-check` fails the build when it is stale, and `make policy-test` runs it in this image in front of stub targets for two runs. The compose stack does not load it yet (2.3). `policy/<domain>/mcp-guardrails.yaml` is the policy part of the MCP guardrail hook's processor (plan 6.7, decision record 0025): its methods, `failClosed`, and the `sub`, `tool` and `risky` metadata, with the domain's risky tools; 6.4 loads it when it turns the hook on. The admin API (15000) has no authentication either; 2.5 leaves only the engine able to reach it.

The file is not baked into the image. The `init` service writes it into the gateway's writable configuration volume on every `up`, in place, with a fresh `config.session.key`, so the gateway never writes a generated key into it, and nothing replaces it by rename (review queue, spikes S1 and S2, item 9).
