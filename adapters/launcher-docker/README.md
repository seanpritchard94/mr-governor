# governor-launcher-docker

The `ToolServerLauncher` port (architecture 7.1; plan 1.9; [decision record 0007](../../docs/decisions/0007-run-store-layout-and-launcher.md)) on the Docker Engine API. Entry point `governor.tool_server_launcher: docker`.

`launch` starts the run's tool server as its own container, `mrg-<target>-<run_id>`, on a bridge network of its own, named as the container and internal by default, which the gateway container (`network.gateway_container`) is attached to and nothing else joins (plan 2.5, [decision record 0012](../../docs/decisions/0012-network-isolation.md)):

1. from the image pinned by digest (a repo digest, or a local build's image id), which the daemon must already hold: it never pulls and never starts a tag;
2. with the launch options as `MRG_LAUNCH_OPTIONS` (JSON), plus `MRG_RUN_ID`, `MRG_TARGET` and `MRG_RUN_STORE_ROOT`, the static `env` and `mounts` from its options, and the run store mounts: `results/` and `checkpoints/` read-only, the run's own subdirectories read-write, never `runs/`;
3. waits for the image's `HEALTHCHECK` (an image without one is refused);
4. registers the target on agentgateway's per-run endpoint `/runs/<run_id>/mcp` through the admin API, and polls `initialize` there until it answers 200 ([decision record 0001](../../docs/decisions/0001-spike-s1-agentgateway-mcp.md)). With the request's probe tokens (`LaunchRequest.probe`, from 2.3) it sends the run's own token until it gets 200, then a token for no run, which must get 403; a 200 for it fails the launch at once, because the gateway is not enforcing the run binding ([record 0018](../../docs/decisions/0018-gateway-enforcement.md)).

**Shared targets** (`gateway.shared_targets`, plan 8.2, [decision record 0019](../../docs/decisions/0019-research-tool-servers.md)): long-lived MCP targets the deployment runs, such as the research domain's `fetch`, each a `name`, a `url` and its own agentgateway `policies` (for example a `backendAuth` that brokers its key from a file the gateway mounts). They join a run's endpoint in the same admin write as its first launched target and leave with its last. The launcher starts nothing for them, and nothing about them is domain- or memory-specific. The compose stack registers memory-service this way (plan 4.4, [record 0029](../../docs/decisions/0029-agent-recall.md)); agentgateway's `failureMode: failOpen` keeps a run's endpoint serving when a shared target is down.

`remove` deregisters, then stops and removes the container, then detaches the gateway and removes the network, and is idempotent. A failed launch undoes what it did.

Options (`DockerLauncherOptions`): `network` (`gateway_container`, and `internal`, default true), `run_store` (`volume`, the engine's own mount of it as `local_root`, and `container_root`), `gateway` (`admin_url`, `admin_socket` for an admin API on a Unix socket, `mcp_url`, `ca_file`, `target_policies`, `shared_targets`), plus the socket, API version (1.45 or later, for volume subpaths), the container's `scheme`, `port`, `mcp_path`, and the timeouts.

The container's DNS alias on its network is derived, not configured (`network_alias`): one DNS label of at most 63 characters, a readable prefix from `<target>-<run_id>` and 16 hex characters of SHA-256 over the exact target and run id. Every run id the core accepts (up to 128 characters, with `.`, `_` and capitals) gets its own resolvable alias, and the gateway is registered against that same alias. TLS does not depend on it: the gateway verifies tool servers against one fixed name (`backendTLS.hostname`, decision record 0009).

The launcher writes no per-endpoint binding rule: the compiled static rule in the gateway's config binds every `/runs/<run_id>/mcp` endpoint to tokens for that run (record 0014), and the probe checks it on each launch.

Tests: `tests/contract/` runs the port's contract suite against the real adapter over in-memory fakes of the Docker and agentgateway APIs (`governor_launcher_docker.fakes`); `tests/unit/` covers each step and its failures. `tests/unit/test_live_docker.py` runs against a real daemon and a real agentgateway when `MRG_LIVE_DOCKER=1` and `MRG_LIVE_TOOL_IMAGE` (an MCP server with a health check on port 8000, such as spike S1's `spike-s1-stub:local`) are set; set `MRG_DOCKER_SOCKET` where the socket is not `/var/run/docker.sock`.
