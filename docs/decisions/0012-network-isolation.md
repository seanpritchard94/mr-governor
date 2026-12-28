# 0012: Network isolation in the compose stack

Status: accepted (subphase 2.5), 2026-12-27. Decided without a human in the loop; see the review queue, Phase 2.5.

## Context

Plan 2.5 asks that only agentgateway reach ds-tools and the other tool servers, that the worker reach only the engine, the gateway and Phoenix's OTLP endpoint, and that tool servers reach neither the gateway's admin API (which has no authentication, decision record 0001) nor its LLM listener (where the gateway adds the provider key). Phase 1's stack (record 0009, item 8) had four networks as a first cut: every gateway port listened on every gateway network, and all tool servers shared one `mrg-tools` network, so a tool server could reach the admin API, the LLM listener and every other run's tool server (review queue 1.7 item 7).

Docker networks have no direction: any two members of a network can open connections to each other. So "the gateway reaches the tool server but not the other way" cannot be a network rule; it has to come from where the gateway listens.

## Decision

1. **One network per launch.** `launcher-docker` makes an internal bridge network for each launch, named as its container (`mrg-<target>-<run_id>`), attaches the gateway container to it (option `network.gateway_container`), starts the tool server on it alone, and removes the network with the container. A failed or cancelled launch removes it too; a network another launch made (409 on create) is never touched. The shared `mrg-tools` network is gone.
2. **The gateway listens only where it must.** The MCP (3443) and LLM (4443) listeners bind to the gateway's fixed address on `control` (`bindAddress`; the address comes from the fixed subnet `${MRG_NET_PREFIX}.0/24`, `.10`). Metrics (15020, which defaulted to all interfaces) and readiness (15021) are on loopback. So on the provider network and on every run's network the gateway has an address with nothing listening on it.
3. **The admin API is a Unix socket, not a port.** `adminAddr: unix:/gateway-admin/admin.sock`, in a volume only the gateway and the engine mount. The directory belongs to the engine's group (10001, setgid), and the gateway image runs with umask 007, so the socket is open to the engine and closed to others. The launcher reaches it with the option `gateway.admin_socket`. No network path reaches the admin API at all, which also removes the DNS ambiguity a separate admin network would have caused (Docker resolves a service name on any network the two containers share).
4. **Internal networks.** `control`, `telemetry` and every run's network are internal: the worker and the tool servers have no route out. Docker publishes no port through an internal network, so the engine and Phoenix each get a network of their own (`engine-edge`, `phoenix-edge`) only for publishing on the host's loopback. `provider` stays routable, for the real provider in 2.6.
5. **The checks run in the stack.** `test_the_networks_deny_every_path_but_the_gateways` (compose layer, both domains) holds a run open by delaying the mock's first answer (`MockTurn.delay_seconds`), then opens TCP connections from inside each container's network namespace (a busybox `nc` sharing it) to every address and port that must be refused, and to the ones that must connect, and checks the mounts and network membership.
6. **Parallel stacks.** `MRG_STACK`, `MRG_TAG` and `MRG_NET_PREFIX` name the project, its volumes, its image tag and its subnet, so two stacks can run on one host (needed here: another subphase's stack was up on the same daemon).

```mermaid
flowchart LR
  worker["agent-worker"] -->|"control: 3443, 4443"| gw["agentgateway"]
  engine -->|"control: 3443"| gw
  engine -.->|"Unix socket: admin API"| gw
  gw -->|"mrg-target-run: 8443"| tool["tool server"]
  tool -.-x|"nothing listens"| gw
  gw -->|provider| mock["mock-llm"]
  worker -->|telemetry| phoenix
  engine -->|telemetry| phoenix
```

## Consequences

- A tool server can reach nothing but the gateway's address on its own network, where nothing listens: not the admin API, the LLM listener, the MCP listener, another run's tool server, the engine, Phoenix, the provider or the internet.
- The worker can reach the engine and all of Phoenix's port (UI and REST as well as OTLP, which Phoenix serves on one port), not only the routes it needs. Narrowing that needs a collector in front of Phoenix (review queue 1.6 item 6).
- Each concurrent run uses one Docker network, taken from the daemon's default address pools (about 30 on Docker Desktop's defaults), which caps concurrent runs per host until the launcher allocates small subnets itself.
- The gateway's control address is fixed, so the subnet must be free on the host; `MRG_NET_PREFIX` moves it.
- The launcher's `network` option changed from a network name to `{gateway_container, internal}`; a configuration with the old string fails validation.
- 2.3's listener changes (jwtAuth, the compiled rules) keep `bindAddress`; a new listener must bind to the control address too, or tool servers can reach it.
- A network left by a crashed engine carries the run's labels (`dev.mr-governor.run-id`, `dev.mr-governor.target`). A later launch of the same run and target reclaims it when nothing but the gateway is attached and no container by its name exists (review round 1); otherwise `remove` cleans it up. Nothing sweeps orphans of runs that never come back.
