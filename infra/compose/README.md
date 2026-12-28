# infra/compose

The full mr-governor stack from one `compose.yaml` (plan 1.7, networks from 2.5, gateway enforcement from 2.3), as of 2026-12-27. The gateway checks every MCP request's token against the engine's JWKS and enforces the stack domain's compiled roles, run binding and tool-call limits (record 0018); the stack runs scripted scenarios against a mock model only.

```sh
make stack-up                          # the example domain
make stack-test                        # an example run through the stack, with mrg-cli
make stack-up MRG_DOMAIN=data-science  # the same stack, serving data science
make stack-test MRG_DOMAIN=data-science
make stack-down
```

`make stack-up` builds every image (the tool servers' too), approves the tool-server images it has just built into the stack's pinned tool catalog (`make stack-catalog`: `mrg catalog approve --image`, which lists each image offline and records its id, in `infra/compose/catalog/<MRG_STACK>/catalog.json`, plan 6.6), checks that the catalog approves every tool the domain's roles name (`mrg policy compile --check --catalog`), then starts the stack and waits until every health check passes. The engine mounts the catalog's directory read-only: the launcher starts only the digests it approves, and preflight fails a run whose tools differ from it. The approval is image-only, so a live target's entry is never re-approved by a build; approve live targets with `mrg catalog approve --live` against the running engine. Plain `docker compose up` works too once the catalog file is in place.

## Services

```mermaid
flowchart LR
  cli["mrg-cli (host)"] -->|"HTTPS :8443"| engine
  engine -->|"HTTPS phase runs"| worker["agent-worker"]
  engine -->|"Docker Engine API"| docker[("docker.sock")]
  engine -->|"admin API, MCP (engine role)"| gw["agentgateway"]
  worker -->|"HTTPS MCP :3443"| gw
  worker -->|"HTTPS LLM :4443"| gw
  gw -->|"HTTPS, per run"| tools["ds-tools or notes<br/>(one container per run)"]
  gw -->|"HTTPS + provider key<br/>(Messages or Chat Completions)"| mock["mock-llm"]
  engine -->|"OTLP over HTTPS"| phoenix
  worker -->|"OTLP over HTTPS"| phoenix
```

| Service | What it is | Reached on |
|---|---|---|
| `init` | One shot, as root, before everything else (`init.sh`): the development CA and certificates (`infra/certs`), the run-store and dataset volumes, the gateway's configuration rendered with a fresh session key and the domain's compiled policy (`MRG_DOMAIN`), the gateway's trust bundle (system CAs plus the stack CA, for the engine's JWKS), and an access-log key (made once per volume) that only the gateway and the engine can read. | nothing |
| `engine` | The run API, the workflow engine and the Docker launcher (`services/engine`). It alone holds the Docker socket, the run-store volume and the gateway's admin socket. It serves the JWKS the gateway checks tokens against, and receives the gateway's access log (`POST /v1/logs`), which feeds its call log (agentgateway's `CallLog` adapter, kept on the `call-log` volume, plan 2.4); the run's audit log takes its tool calls from it. | `https://localhost:8443` on the host's loopback |
| `agent-worker` | The phase-run API and the reference runtime (`services/agent-worker`). It holds no provider key and no other credential. | the `control` network |
| `agentgateway` | MCP on 3443 (one endpoint per run, `/runs/<run_id>/mcp`) and the LLM listener on 4443 (Anthropic's Messages API and OpenAI's Chat Completions API), with the provider keys (`infra/agentgateway`). Both listen only on its fixed `control` address; the admin API is a Unix socket. | `control`, `provider`, and each run's own network |
| `mock-llm` | The default model provider: Anthropic's Messages API and OpenAI's Chat Completions API, answered from one script (`infra/mock-llm`, plan 3.6). The gateway sends it `claude-*` and `gpt-*` models. Its control API is for the tests. | `provider`; control on `127.0.0.1:18080` |
| `phoenix` | Traces and evaluations (`infra/phoenix`). | `telemetry`; UI on `https://localhost:6006` |
| tool servers | One container per run, `mrg-<target>-<run_id>`, started and removed by the engine's launcher from `mr-governor/ds-tools:dev` or `mr-governor/example:dev`. | the gateway only, on a network of their own |

## Networks (plan 2.5)

Each container gets only the routes it needs, and `make stack-test` checks every denied path from inside the containers' own network namespaces (`test_the_networks_deny_every_path_but_the_gateways` in `apps/mrg-cli/tests/compose`).

```mermaid
flowchart LR
  subgraph control["control (internal, fixed subnet)"]
    engine
    worker["agent-worker"]
    gwc["agentgateway<br/>MCP 3443, LLM 4443<br/>on its fixed address only"]
  end
  subgraph telemetry["telemetry (internal)"]
    phoenix
  end
  subgraph run["mrg-&lt;target&gt;-&lt;run_id&gt; (internal, one per run)"]
    tool["tool server"]
  end
  subgraph provider
    mock["mock-llm"]
  end
  engine -. "Unix socket (admin API)" .- gwc
  engine --- telemetry
  worker --- telemetry
  gwc --- run
  gwc --- provider
```

| Network | Members | Why |
|---|---|---|
| `control` | engine, agent-worker, agentgateway | The worker's only route to the gateway and the engine. Internal, with a fixed subnet (`${MRG_NET_PREFIX}.0/24`, default `10.231.0.0/24`), so the gateway has a fixed address there (`.10`) for its listeners to bind to. |
| `telemetry` | Phoenix, engine, agent-worker | Only the span exporters (review queue 1.6 item 6). Internal. |
| `provider` | agentgateway, mock-llm | The gateway's route to the model provider. Not internal: a live run (2.6) reaches the real provider from here. The gateway listens on nothing here. |
| `mrg-<target>-<run_id>` | that run's tool server, agentgateway | Made by the launcher for each launch and removed with it (`launcher-docker`, option `network`). Internal. The gateway listens on nothing here, so a tool server can reach no gateway port, no other service, no other run's tool server and no internet. |
| `engine-edge`, `phoenix-edge` | the engine; Phoenix | Their own, only so Docker can publish their ports on the host's loopback (Docker publishes no port through an internal network). |

The gateway's admin API has no authentication, so no network reaches it: it is a Unix socket in the `gateway-admin` volume, which only the gateway and the engine mount. The socket's directory belongs to the engine's group (10001, setgid) and the gateway makes the socket with umask 007, so the socket is open to the engine and closed to everyone else. The gateway's metrics and readiness ports listen on its loopback only.

What the networks do not separate: the worker reaches all of Phoenix's port 6006 (UI and REST API as well as OTLP), because Phoenix serves them on one port, and the engine as a whole, not only the routes the worker needs.

Volumes: `mrg-certs` (the CA and one directory per service; each service mounts only its own and `ca/`), `mrg-runstore` (`runstore-fs`'s three trees, owned by uid 10001), `mrg-datasets` (a copy of `datasets/`, mounted read-only at `/datasets` in each ds-tools container), the gateway's writable configuration, the gateway's admin socket, the engine's signing keys (`engine-keys`, mounted only by the engine, for `identity-local`, plan 2.1), the engine's call log (`call-log`, mounted only by the engine, plan 2.4), and Phoenix's data. The launcher mounts the first three into launched containers by name, so they are named after the stack (`MRG_STACK`, default `mrg`): two stacks can share a Docker host when each has its own `MRG_STACK`, `MRG_TAG`, `MRG_NET_PREFIX` and host ports.

## TLS

Every hop between containers is HTTPS and verified against the development CA. The launched tool servers share one certificate, for `tool-server.mrg.internal`, and the gateway verifies them against that name (`backendTLS.hostname` in the launcher's `target_policies`) rather than against each container's network alias (a DNS label derived from `<target>-<run_id>` and a hash of both, so it fits DNS for any run id), so the certificate does not depend on the run id. The engine's certificate also covers `localhost`, for `mrg-cli` on the host, which trusts `infra/certs/out/ca.crt` (copied there by `init`).

## Settings

| Variable | Default | What it sets |
|---|---|---|
| `MRG_DOMAIN` | `example` | The domain pack the engine and the worker serve. |
| `MRG_MODEL` | `claude-haiku-5-5` | The model bound to the `standard` tier. It must be in the model catalog (`governor_core.model_catalog`), which prices it. |
| `MRG_PROVIDER_KEY` | `mock-provider-key` | The provider key the gateway holds and the mock checks. A dummy: never put a real key in the stack before 2.6. |
| `MRG_ENGINE_PORT` | `8443` | The engine's port on the host's loopback. |
| `MRG_MOCK_LLM_CONTROL_PORT` | `18080` | The mock's control port on the host's loopback. |
| `PHOENIX_HOST_PORT` | `6006` | Phoenix's port on the host's loopback. |
| `MRG_DOCKER_GID` | read from the socket | The group the engine joins to use the Docker socket. |
| `MRG_STACK` | `mrg` | The compose project, and the prefix of the volumes the launcher mounts by name. |
| `MRG_TAG` | `dev` | The tag of the stack's images (`mr-governor/<name>:<tag>`). |
| `MRG_NET_PREFIX` | `10.231.0` | The first three octets of the `control` network's /24; the gateway is `.10` on it. Change it if the subnet is taken on your machine. |

## Runs

```sh
export MRG_CA_FILE=infra/certs/out/ca.crt
uv run mrg submit --launch '{"topic": "Tides", "facts": ["The moon pulls the sea."]}' --follow
uv run mrg submit --launch '{"data_path": "/datasets/sample-classification"}' --param target_col=churned --follow
```

Datasets go in `datasets/` (only the sample is tracked); `init` copies them into the datasets volume on each `up`, and a run names them under `/datasets`. The mock answers from the script loaded last (`PUT http://127.0.0.1:18080/_mock/script`, as `apps/mrg-cli/tests/compose/scenarios/` do), one turn per model call, on either wire protocol.

Start order: `init`, then the engine (healthy), then the gateway, which needs the engine's JWKS and access-log endpoint, then the worker. `init` runs again on every `up` and rewrites the gateway's configuration, which drops any run registered on it, so do not `up` while a run is going.
