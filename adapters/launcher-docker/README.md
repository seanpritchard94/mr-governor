# governor-launcher-docker

Starts each run's tool servers as their own Docker containers, on networks of their own, and registers them with agentgateway on the run's private endpoint. It exists so every run gets fresh, isolated tool servers that only the gateway can reach, started from images approved by digest.

## Where it fits

This is an adapter: it implements the `ToolServerLauncher` port (`governor_core.ports.launcher`). It runs in the **engine** container, which alone holds the Docker socket. The engine's `WorkflowEngine` calls `launch` once per target when a run starts and `remove` when it ends. The adapter calls:

- the **Docker Engine API**, over the Unix socket, to make networks and containers;
- **agentgateway's admin API**, to register each container as a target on `/runs/<run_id>/mcp`, and then the gateway's MCP listener, to probe the new endpoint.

The workers never see the tool servers directly: they call them through the gateway, with a phase token for their run. See [architecture section 7.1](../../docs/design/reference-architecture.md#71-identity-and-tool-access-at-the-mcp-gateway) and step 2 of [follow one run through the code](../../docs/guides/codebase-tour.md#follow-one-run-through-the-code).

## Using it

Entry point: group `governor.tool_server_launcher`, name `docker` (`governor_launcher_docker.loader:load`). The engine selects it with `GOVERNOR_LAUNCHER` (the default is the core's `stub` launcher, which starts nothing). A shortened version of the compose stack's setting:

```
GOVERNOR_LAUNCHER='{"adapter": "docker", "options": {
  "network": {"gateway_container": "mrg-agentgateway-1"},
  "env": {"MRG_MCP_TLS_CERT_FILE": "/certs/self/tls.crt", "MRG_MCP_TLS_KEY_FILE": "/certs/self/tls.key"},
  "mounts": [{"source": "mrg-certs", "subpath": "tool-server", "target": "/certs/self"}],
  "run_store": {"volume": "mrg-runstore", "local_root": "/runstore"},
  "gateway": {"admin_url": "http://agentgateway-admin", "admin_socket": "/gateway-admin/admin.sock",
              "mcp_url": "https://agentgateway:3443", "ca_file": "/certs/ca/ca.crt"}}}'
```

See `infra/compose/compose.yaml` for the full value, including `target_policies` and `shared_targets`.

Options (`DockerLauncherOptions` in `governor_launcher_docker.options`):

| Option | Default | Meaning |
|---|---|---|
| `network.gateway_container` | required | The gateway's container name or id, attached to each launch's network. |
| `network.internal` | `true` | No route out of the launch's network, so the tool server cannot reach the internet. |
| `run_store.volume` | required | The run store's Docker volume. |
| `run_store.local_root` | required | Where the engine itself mounts that volume, so the launcher can create the run's directories first. |
| `run_store.container_root` | `/runstore` | Where launched containers see it. |
| `gateway.admin_url` | required | agentgateway's admin API. With `admin_socket`, it only names the host. |
| `gateway.admin_socket` | none | The admin API's Unix socket. The admin API has no authentication, so the stack serves it on a socket only the engine and gateway mount. |
| `gateway.mcp_url` | required | The MCP listener's base URL as workers reach it. |
| `gateway.ca_file` | system store | The CA for the listener's certificate. |
| `gateway.target_policies` | `{}` | agentgateway policies copied into every launched target (for example its `backendTLS`). |
| `gateway.shared_targets` | `()` | Long-lived targets that join run endpoints (below). |
| `gateway.ready_timeout_seconds` | `30` | How long to wait for the endpoint to answer. |
| `env`, `mounts` | none | Environment and mounts every launched container gets, such as TLS files or a datasets volume. |
| `docker_socket` | `/var/run/docker.sock` | The Docker daemon's socket. |
| `api_version` | `v1.45` | Docker Engine API version; 1.45 is the first with volume subpaths. |
| `scheme`, `port`, `mcp_path` | `https`, `8443`, `/mcp` | Where the tool server listens inside its container. |
| `health_timeout_seconds`, `poll_interval_seconds`, `stop_timeout_seconds` | `120`, `0.5`, `10` | Timeouts. |

### What `launch` does

For one `LaunchRequest` (run id, target, image digest, the domain's launch options, probe tokens, shared targets):

1. **Isolate.** Make a bridge network named as the container, `mrg-<target>-<run_id>`, and attach the gateway to it. Only the tool server and the gateway join it, so nothing else (the worker, another run's tool server) has a route to the tool server.
2. **Start** the container from the image pinned by digest (a repo digest, or a local build's image id). The daemon must already hold it: the launcher never pulls and never starts a tag. The digest is the one the pinned tool catalog approved. The container gets:
   - `MRG_LAUNCH_OPTIONS` (the launch options as JSON), `MRG_RUN_ID`, `MRG_TARGET` and `MRG_RUN_STORE_ROOT`, plus the static `env` and `mounts`;
   - the run store mounts: every run's `results/` and `checkpoints/` read-only, its own run's subdirectories read-write on top, and never `runs/` (the engine's records).
3. **Wait** for the image's `HEALTHCHECK`. An image without one is refused.
4. **Register** the target on the run's endpoint through the admin API, then probe `initialize` there until it answers. With probe tokens, it sends the run's own token until it gets HTTP 200, then a token for another run, which must get 403. A 200 for that one fails the launch at once, because the gateway is not enforcing the run binding.

If any step fails, `launch` undoes what it did. `remove` deregisters the target, stops and removes the container, then detaches the gateway and removes the network. Removing twice is not an error.

The launcher writes no per-endpoint authorization rule. The static rule compiled into the gateway's configuration (see [`gateway-agentgateway`](../gateway-agentgateway/)) binds every `/runs/<run_id>/mcp` to tokens for that run, and the probe checks it on every launch.

The container's DNS alias on its network is derived, not configured (`network_alias`): one DNS label of at most 63 characters, a readable prefix from `<target>-<run_id>` and 16 hex characters of a SHA-256 over the exact target and run id. Every run id the core accepts (up to 128 characters, with `.`, `_` and capitals) gets its own alias. TLS does not depend on it: the gateway verifies every tool server against one fixed name (`backendTLS.hostname`).

### Shared targets

`gateway.shared_targets` are long-lived MCP targets the deployment runs, such as the research domain's `fetch` and memory-service. Each has a `name`, a `url` and its own agentgateway `policies` (for example a `backendAuth` that brokers its key from a file the gateway mounts, so the secret never passes through the engine). The launcher starts nothing for them. When a run's launched target registers, the shared targets the request names (`LaunchRequest.shared_targets`, the targets the run's domain calls) join the same endpoint in the same admin write, and they leave with the run's last launched target. A shared target the request does not name never joins: a data-science run never gets `fetch`. Which roles may call their tools is still the domain's compiled policy.

## Extension points

It implements `ToolServerLauncher` (`launch` and `remove`) and passes `ToolServerLauncherContract` from `governor_testkit.contracts.launcher`.

To launch tool servers somewhere else, such as Kubernetes or a cloud container service, write a sibling adapter (for example `adapters/launcher-kubernetes`) that gives each run's tool servers the same guarantees: started by digest only, reachable only by the gateway, run store mounts isolated by run, readiness checked, the run binding probed, and every step undone on failure. Pass the contract suite and publish a loader under `governor.tool_server_launcher`.

Inside this adapter, the two outside APIs are behind small Protocols: `DockerEngine` (`docker_api.py`) and `GatewayRegistrar` (`gateway.py`). A launcher for the same Docker setup with a different gateway would replace `AgentgatewayRegistrar` only.

## Tests

```
uv run pytest adapters/launcher-docker
```

- `tests/contract/` runs `ToolServerLauncherContract` against the real adapter over in-memory fakes of the Docker and agentgateway APIs (`governor_launcher_docker.fakes`).
- `tests/unit/` covers each step and its failures.
- `tests/unit/test_live_docker.py` runs against a real Docker daemon and a real agentgateway, and is skipped unless `MRG_LIVE_DOCKER=1`. It needs `MRG_LIVE_TOOL_IMAGE` (an MCP server with a health check, serving on port 8000 at `/mcp`, such as spike S1's `spike-s1-stub:local`), and optionally `MRG_LIVE_GATEWAY_IMAGE` (default `cr.agentgateway.dev/agentgateway:v1.8.1`) and `MRG_DOCKER_SOCKET`.

## Learn more

- [Decision record 0007](../../docs/decisions/0007-run-store-layout-and-launcher.md): the run store layout and the launcher.
- [Decision record 0012](../../docs/decisions/0012-network-isolation.md): network isolation.
- [Decision record 0018](../../docs/decisions/0018-gateway-enforcement.md): the run-binding probe.
- [Decision record 0022](../../docs/decisions/0022-pinned-tool-catalog.md): the pinned tool catalog.
- [Decision record 0046](../../docs/decisions/0046-research-tool-servers.md) and [0026](../../docs/decisions/0026-leak-review.md): shared targets, and which runs they join.
- [`runstore-fs`](../runstore-fs/): the run store whose volume it mounts.
