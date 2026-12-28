# infra/compose

The full mr-governor stack from one `compose.yaml` (plan 1.7), as of 2026-12-27. Phase 1's gateway is a pass-through: it checks no tokens and enforces no roles yet (Phase 2 adds both), so the stack runs scripted scenarios against a mock model only.

```sh
make stack-up                          # the example domain
make stack-test                        # an example run through the stack, with mrg-cli
make stack-up MRG_DOMAIN=data-science  # the same stack, serving data science
make stack-test MRG_DOMAIN=data-science
make stack-down
```

`make stack-up` builds every image (the tool servers' too), then starts the stack and waits until every health check passes. It passes the engine the ids of the tool-server images it has just built (`docker image inspect --format '{{.Id}}'`), and the launcher starts only those images (review queue, 1.9 item 5). Plain `docker compose up` works too once `MRG_DS_TOOLS_IMAGE` and `MRG_NOTES_IMAGE` hold those ids.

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
| `init` | One shot, as root, before everything else (`init.sh`): the development CA and certificates (`infra/certs`), the run-store and dataset volumes, and the gateway's configuration with a fresh session key. | nothing |
| `engine` | The run API, the workflow engine and the Docker launcher (`services/engine`). It alone holds the Docker socket and the run-store volume. | `https://localhost:8443` on the host's loopback |
| `agent-worker` | The phase-run API and the reference runtime (`services/agent-worker`). It holds no provider key and no other credential. | the `control` network |
| `agentgateway` | MCP on 3443 (one endpoint per run, `/runs/<run_id>/mcp`) and the LLM listener on 4443 (Anthropic's Messages API and OpenAI's Chat Completions API), with the provider keys (`infra/agentgateway`). | `control`, `tools`, `provider` |
| `mock-llm` | The default model provider: Anthropic's Messages API and OpenAI's Chat Completions API, answered from one script (`infra/mock-llm`, plan 3.6). The gateway sends it `claude-*` and `gpt-*` models. Its control API is for the tests. | `provider`; control on `127.0.0.1:18080` |
| `phoenix` | Traces and evaluations (`infra/phoenix`). | `telemetry`; UI on `https://localhost:6006` |
| tool servers | One container per run, `mrg-<target>-<run_id>`, started and removed by the engine's launcher from `mr-governor/ds-tools:dev` or `mr-governor/example:dev`. | the `tools` network only |

Networks: `control` (engine, worker, gateway), `tools` (`mrg-tools`: the gateway and the launched tool servers), `provider` (the gateway and the mock) and `telemetry` (Phoenix and the two span exporters, the engine and the worker; tool servers never join it, review queue 1.6 item 6). This is a first cut of 2.5's isolation, not its enforcement: the gateway's admin API listens on all of the gateway's networks, so the worker and the launched tool servers can reach it, and tool servers can reach the LLM listener, until 2.5 (review queue, 1.7 item 7).

Volumes: `mrg-certs` (the CA and one directory per service; each service mounts only its own and `ca/`), `mrg-runstore` (`runstore-fs`'s three trees, owned by uid 10001), `mrg-datasets` (a copy of `datasets/`, mounted read-only at `/datasets` in each ds-tools container), the gateway's writable configuration, the engine's signing keys (`engine-keys`, mounted only by the engine, for `identity-local`, plan 2.1), and Phoenix's data. The launcher mounts the first three into launched containers by name, so they have fixed names and one stack runs per Docker host.

## TLS

Every hop between containers is HTTPS and verified against the development CA. The launched tool servers share one certificate, for `tool-server.mrg.internal`, and the gateway verifies them against that name (`backendTLS.hostname` in the launcher's `target_policies`) rather than against each container's network alias (a DNS label derived from `<target>-<run_id>` and a hash of both, so it fits DNS for any run id), so the certificate does not depend on the run id. The engine's certificate also covers `localhost`, for `mrg-cli` on the host, which trusts `infra/certs/out/ca.crt` (copied there by `init`).

## Settings

| Variable | Default | What it sets |
|---|---|---|
| `MRG_DOMAIN` | `example` | The domain pack the engine and the worker serve. |
| `MRG_MODEL` | `claude-haiku-4-5` | The model bound to the `standard` tier. |
| `MRG_PROVIDER_KEY` | `mock-provider-key` | The provider key the gateway holds and the mock checks. A dummy: never put a real key in the stack before 2.6. |
| `MRG_ENGINE_PORT` | `8443` | The engine's port on the host's loopback. |
| `MRG_MOCK_LLM_CONTROL_PORT` | `18080` | The mock's control port on the host's loopback. |
| `PHOENIX_HOST_PORT` | `6006` | Phoenix's port on the host's loopback. |
| `MRG_DOCKER_GID` | read from the socket | The group the engine joins to use the Docker socket. |

## Runs

```sh
export MRG_CA_FILE=infra/certs/out/ca.crt
uv run mrg submit --launch '{"topic": "Tides", "facts": ["The moon pulls the sea."]}' --follow
uv run mrg submit --launch '{"data_path": "/datasets/sample-classification"}' --param target_col=churned --follow
```

Datasets go in `datasets/` (only the sample is tracked); `init` copies them into the datasets volume on each `up`, and a run names them under `/datasets`. The mock answers from the script loaded last (`PUT http://127.0.0.1:18080/_mock/script`, as `apps/mrg-cli/tests/compose/scenarios/` do), one turn per model call, on either wire protocol.

`init` runs again on every `up` and rewrites the gateway's configuration, which drops any run registered on it, so do not `up` while a run is going.
