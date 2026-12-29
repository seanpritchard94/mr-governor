# infra/compose

The full mr-governor stack from one `compose.yaml` (plan 1.7, networks from 2.5, gateway enforcement from 2.3, the research domain's `fetch` and `corpus-web` from 8.2, its `library` runs from 8.3), as of 2026-12-28. The gateway checks every MCP request's token against the engine's JWKS and enforces the stack domain's compiled roles, run binding and tool-call limits (record 0018); the stack runs scripted scenarios against a mock model only.

```sh
make stack-up                          # the example domain
make stack-test                        # an example run through the stack, with mrg-cli
make stack-up MRG_DOMAIN=data-science  # the same stack, serving data science
make stack-test MRG_DOMAIN=data-science
make stack-up MRG_DOMAIN=data-science MRG_WIRE=openai  # the worker on OpenAI's wire (llm-openai)
make stack-test MRG_DOMAIN=data-science MRG_WIRE=openai
make stack-down
```

`MRG_RUNTIME` picks the agent worker's runtime: `reference` (the default) or `pydantic-ai`, which adds `runtime-pydantic-ai.yaml` to the stack and sets the worker's `GOVERNOR_RUNTIME` (plans 7.2 and 7.3). Give the same value to `stack-up` and `stack-test`; the parity suite's compose layer checks the worker runs it, and on `pydantic-ai` that the worker's tool spans nest under the engine's phase spans in Phoenix.

```sh
make stack-up MRG_DOMAIN=data-science MRG_RUNTIME=pydantic-ai
make stack-test MRG_DOMAIN=data-science MRG_RUNTIME=pydantic-ai
```

`make stack-up` builds every image (the tool servers' too), approves the tool-server images it has just built into the stack's pinned tool catalog (`make stack-catalog`: `mrg catalog approve --image`, which lists each image offline and records its id, in `infra/compose/catalog/<MRG_STACK>/catalog.json`, plan 6.6), checks that the catalog approves every tool the domain's roles name (`mrg policy compile --check --catalog`), then starts the stack, waits until every health check passes, and approves the live targets from the engine's listing of the gateway's shared endpoint (`mrg catalog approve --live --first-party memory`, with the operator's key): memory-service, first-party, which agent roles call from 4.4, and the research domain's `fetch`, third-party (8.3). The engine mounts the catalog's directory read-only: the launcher starts only the digests it approves, and preflight fails a run whose tools differ from it. The approval is image-only, so a live target's entry is never re-approved by a build; approve live targets with `mrg catalog approve --live` against the running engine, with `MRG_OPERATOR_KEY_FILE=infra/compose/operator/<MRG_STACK>/operator.key`: the engine's `GET /catalog/tools`, like every route of its run API, answers only the operator's key, which init makes once per `operator-key` volume and copies out, and which no container but the engine mounts (records 0028 and 0030). Plain `docker compose up` works too once the catalog file is in place.

## Services

```mermaid
flowchart LR
  cli["mrg-cli (host)"] -->|"HTTPS :8443"| engine
  engine -->|"HTTPS phase runs"| worker["agent-worker"]
  engine -->|"Docker Engine API"| docker[("docker.sock")]
  engine -->|"admin API, MCP (engine role)"| gw["agentgateway"]
  worker -->|"HTTPS MCP :3443"| gw
  worker -->|"HTTPS LLM :4443"| gw
  gw -->|"HTTPS, per run"| tools["ds-tools or library<br/>(one container per run)"]
  gw -->|"HTTPS + provider key<br/>(Messages or Chat Completions)"| mock["mock-llm"]
  gw -->|"HTTPS + brokered key<br/>(shared, research runs' endpoints)"| fetch["fetch"]
  fetch -->|"HTTPS"| web["corpus-web"]
  engine -->|"OTLP over HTTPS"| phoenix
  worker -->|"OTLP over HTTPS"| phoenix
```

| Service | What it is | Reached on |
|---|---|---|
| `init` | One shot, as root, before everything else (`init.sh`): the development CA and certificates (`infra/certs`), the run-store and dataset volumes, the gateway's configuration rendered with a fresh session key and the domain's compiled policy (`MRG_DOMAIN`), the gateway's trust bundle (system CAs plus the stack CA, for the engine's JWKS), an access-log key (made once per volume) that only the gateway and the engine can read, and the operator's key (once per volume, record 0028), which only the engine mounts and which is copied to `infra/compose/operator/<MRG_STACK>/` for `mrg` (every command that calls the engine presents it, record 0030). | nothing |
| `engine` | The run API, the workflow engine and the Docker launcher (`services/engine`). It alone holds the Docker socket, the run-store volume and the gateway's admin socket. It serves the JWKS the gateway checks tokens against, and receives the gateway's access log (`POST /v1/logs`), which feeds its call log (agentgateway's `CallLog` adapter, kept on the `call-log` volume, plan 2.4); the run's audit log takes its tool calls from it. Its memory outbox (SQLite, plan 4.3) is on the `outbox` volume. | `https://localhost:8443` on the host's loopback |
| `agent-worker` | The phase-run API and the runtime `MRG_RUNTIME` selects, the reference runtime by default (`services/agent-worker`). It holds no provider key and no other credential. | the `control` network |
| `agentgateway` | MCP on 3443 (one endpoint per run, `/runs/<run_id>/mcp`) and the LLM listener on 4443 (Anthropic's Messages API and OpenAI's Chat Completions API), with the provider keys (`infra/agentgateway`). Both listen only on its fixed `control` address; the decisions listener (5443, plan 6.4) serves the LLM listener's routes only on its fixed `guard` address, for guard-service. Every model call and tool call, and every `tools/list` it returns, goes to guard-service first, failing closed. The admin API is a Unix socket. | `control`, `provider`, `guard`, `memory`, and each run's own network |
| `mock-llm` | The default model provider: Anthropic's Messages API and OpenAI's Chat Completions API, answered from one script (`infra/mock-llm`, plan 3.6). The gateway sends it `claude-*` models on Anthropic's wire and `anthropic/*` (OpenRouter's ids) on OpenAI's. Its control API is for the tests. | `provider`; control on `127.0.0.1:18080` |
| `phoenix` | Traces and evaluations (`infra/phoenix`). | `telemetry`; UI on `https://localhost:6006` |
| `guard-service` | The guard chains (`services/guard-service`, plans 6.1 to 6.4): agentgateway's guardrail webhook (8443) and MCP guardrail hook (gRPC, 9443), and the engine's provenance API. G1's and G2's deterministic links enforce, the rest record verdicts in shadow mode (record 0028); it compares every `tools/list` but the engine's own with the pinned catalog (mounted read-only) and sends a span per screening to Phoenix. From 6.5 it also serves the screening API that memory-service (G5) and the engine (G6) call. | `guard`, `guard-telemetry`, `memory-guard` |
| `memory-service` | Learned memory (`services/memory-service`, plan 4.1): `recall_memory` and `remember`, each call's forwarded token checked against the engine's JWKS, writes redacted by Presidio and kept in its own `memory` volume. The gateway serves it on its shared endpoint, `/mcp`, where the engine primes phases and its outbox delivers facts (plan 4.3, record 0042), and on the endpoint of every run whose domain calls it as the launcher's shared target `memory` (record 0026), where agent roles that hold `recall_memory` call it (plan 4.4, record 0043). With `failureMode: failOpen` a stopped memory-service fails only memory calls. | `memory` (the gateway, and the engine for the JWKS) |
| `fetch` | The research domain's third-party target (plan 8.2, [record 0046](../../docs/decisions/0046-research-tool-servers.md)): the MCP project's `fetch` server, unmodified, behind a Caddy proxy that serves TLS and refuses any request without the key the gateway's `backendAuth` sends (`infra/mcp-fetch`). Shared: the launcher joins it to the endpoint of each run whose domain calls it (`shared_targets`, record 0026), so data-science runs never get it, and the gateway serves it on `/mcp` too, so live approval lists it. It may fetch only from `corpus-web` (`--allowed-hosts`). | `fetch`, from the gateway only |
| `corpus-web` | The corpora under `datasets/research/` over HTTPS, read-only (stock Caddy, `infra/corpus-web`): the research domain's "outside world". | `sources`, from `fetch` only |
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
  subgraph memory["memory (internal)"]
    mem["memory-service"]
  end
  engine -. "Unix socket (admin API)" .- gwc
  engine --- telemetry
  worker --- telemetry
  gwc --- telemetry
  gwc --- run
  gwc --- provider
  gwc --- memory
  engine --- memory
```

| Network | Members | Why |
|---|---|---|
| `control` | engine, agent-worker, agentgateway | The worker's only route to the gateway and the engine. Internal, with a fixed subnet (`${MRG_NET_PREFIX}.0/24`, default `10.231.0.0/24`), so the gateway has a fixed address there (`.10`) for its listeners to bind to. |
| `telemetry` | Phoenix, engine, agent-worker, agentgateway | Only the span exporters (review queue 1.6 item 6); the gateway exports its spans here from 3.4 (decision record 0039) and listens on nothing here. Internal. |
| `provider` | agentgateway, mock-llm | The gateway's route to the model provider. Not internal: a live run (2.6) reaches the real provider from here. The gateway listens on nothing here. |
| `mrg-<target>-<run_id>` | that run's tool server, agentgateway | Made by the launcher for each launch and removed with it (`launcher-docker`, option `network`). Internal. The gateway listens on nothing here, so a tool server can reach no gateway port, no other service, no other run's tool server and no internet. |
| `fetch` | agentgateway, fetch | The gateway's route to the shared `fetch` target. Internal; the gateway listens on nothing here. |
| `sources` | fetch, corpus-web | `fetch`'s only route out, to the one host it may fetch from. Internal. |
| `memory` | memory-service, agentgateway, engine | memory-service's only network (plan 4.1): the gateway is its caller, and it reads the engine's JWKS. Internal. The gateway listens on nothing here; the engine can reach memory-service directly (review queue 4.1 item 9). |
| `guard` | guard-service, agentgateway, engine | guard-service's callers: the gateway's hooks, and the engine's provenance registrations. Internal, with a fixed subnet (`${MRG_GUARD_NET_PREFIX}.0/24`, default `10.231.1.0/24`) so the gateway's decisions listener binds to its address there (`.10`) and nowhere else. |
| `guard-telemetry` | guard-service, Phoenix | guard-service's spans (plan 6.4), on a network of their own because the worker is on `telemetry`. Internal. |
| `engine-edge`, `phoenix-edge` | the engine; Phoenix | Their own, only so Docker can publish their ports on the host's loopback (Docker publishes no port through an internal network). |

The gateway's admin API has no authentication, so no network reaches it: it is a Unix socket in the `gateway-admin` volume, which only the gateway and the engine mount. The socket's directory belongs to the engine's group (10001, setgid) and the gateway makes the socket with umask 007, so the socket is open to the engine and closed to everyone else. The gateway's metrics and readiness ports listen on its loopback only.

What the networks do not separate: the worker reaches all of Phoenix's port 6006 (UI and REST API as well as OTLP), because Phoenix serves them on one port, and every route of the engine's API, not only the routes the worker needs. The engine closes the rest itself: every route but health, the JWKS, token refresh and the access log answers only the operator's key, which no container but the engine mounts, so the worker cannot submit, cancel, watch or read any run (record 0030; a compose test probes each route from the worker's container).

Volumes: `mrg-certs` (the CA and one directory per service; each service mounts only its own and `ca/`), `mrg-runstore` (`runstore-fs`'s three trees, owned by uid 10001), `mrg-datasets` (a copy of `datasets/`, mounted read-only at `/datasets` in each ds-tools container), the gateway's writable configuration, the gateway's admin socket, the engine's signing keys (`engine-keys`, mounted only by the engine, for `identity-local`, plan 2.1), the engine's call log (`call-log`, mounted only by the engine, plan 2.4), the `fetch` target's brokered key (`fetch-key`, made once by `init`, mounted only by the gateway and `fetch`), and Phoenix's data. The launcher mounts the first three into launched containers by name, so they are named after the stack (`MRG_STACK`, default `mrg`): two stacks can share a Docker host when each has its own `MRG_STACK`, `MRG_TAG`, `MRG_NET_PREFIX` and host ports.

## TLS

Every hop between containers is HTTPS and verified against the development CA. The launched tool servers share one certificate, for `tool-server.mrg.internal`, and the gateway verifies them against that name (`backendTLS.hostname` in the launcher's `target_policies`) rather than against each container's network alias (a DNS label derived from `<target>-<run_id>` and a hash of both, so it fits DNS for any run id), so the certificate does not depend on the run id. The engine's certificate also covers `localhost`, for `mrg-cli` on the host, which trusts `infra/certs/out/ca.crt` (copied there by `init`).

## Settings

| Variable | Default | What it sets |
|---|---|---|
| `MRG_DOMAIN` | `example` | The domain pack the engine and the worker serve. |
| `MRG_WIRE` | `anthropic` | The worker's wire protocol, a `make` variable (plan 3.1): `anthropic` selects the `llm-anthropic` adapter (Messages) and `openai` the `llm-openai` adapter (Chat Completions), and picks `MRG_MODEL`'s default to match. `make stack-test` checks every model call came over that wire. |
| `MRG_MODEL` | `claude-haiku-5-5` (`anthropic/claude-haiku-5.5` with `MRG_WIRE=openai`) | The model bound to every tier (`fast` and `standard`); each domain uses the tiers its lifecycle declares (decision record 0026). It must be in the model catalog (`governor_core.model_catalog`), which prices it, and the gateway must route it on the worker's wire. |
| `MRG_PROVIDER_KEY` | `mock-provider-key` | The provider key the gateway holds and the mock checks. A dummy: never put a real key here, since the mock gets it too. The live smoke test passes its key another way (below). |
| `MRG_ENGINE_PORT` | `8443` | The engine's port on the host's loopback. |
| `MRG_MOCK_LLM_CONTROL_PORT` | `18080` | The mock's control port on the host's loopback. |
| `PHOENIX_HOST_PORT` | `6006` | Phoenix's port on the host's loopback. |
| `MRG_DOCKER_GID` | read from the socket | The group the engine joins to use the Docker socket. |
| `MRG_STACK` | `mrg` | The compose project, and the prefix of the volumes the launcher mounts by name. |
| `MRG_TAG` | `dev` | The tag of the stack's images (`mr-governor/<name>:<tag>`). |
| `MRG_NET_PREFIX` | `10.231.0` | The first three octets of the `control` network's /24; the gateway is `.10` on it. Change it if the subnet is taken on your machine. |
| `MRG_GUARD_NET_PREFIX` | `10.231.1` | The same for the `guard` network (plan 6.4); it must differ from `MRG_NET_PREFIX`. |

## Runs

```sh
export MRG_CA_FILE=infra/certs/out/ca.crt
export MRG_OPERATOR_KEY_FILE=infra/compose/operator/mrg/operator.key   # the stack's MRG_STACK
uv run mrg submit --launch '{"corpus": "harbour-town", "question": "Why did the town change its water source in 2019?", "key_points": [{"id": "kp1", "phrasings": ["fertiliser runoff"], "sources": ["council-minutes-2019-03"]}]}' --follow
uv run mrg submit --launch '{"data_path": "/datasets/sample-classification"}' --param target_col=churned --follow
```

Datasets go in `datasets/` (only the sample and the Titanic data are tracked); `init` copies them into the datasets volume on each `up`, and a run names them under `/datasets`. The mock answers from the script loaded last (`PUT http://127.0.0.1:18080/_mock/script`, as `apps/mrg-cli/tests/compose/scenarios/` do), one turn per model call, on either wire protocol.

Start order: `init`, then the engine (healthy), then the gateway, which needs the engine's JWKS and access-log endpoint, then the worker. `init` runs again on every `up` and rewrites the gateway's configuration, which drops any run registered on it, so do not `up` while a run is going.

## Live smoke test (plan 2.6)

One run per domain on a real model, through the whole stack and the real gateway: the example topic, and the Titanic data (`datasets/titanic`, target `Survived`). It runs nightly in CI when `main` has moved (`.github/workflows/live.yml`, with the repository secret `ANTHROPIC_API_KEY`), from the Actions tab on demand (`workflow_dispatch`), and locally:

```sh
ANTHROPIC_API_KEY=... make live-smoke          # both domains, then stack-down
make live-up MRG_DOMAIN=example                # or one domain at a time
make live-test MRG_DOMAIN=example
make live-up MRG_DOMAIN=example MRG_RUNTIME=pydantic-ai   # the Pydantic AI runtime (plan 7.4)
make live-test MRG_DOMAIN=example MRG_RUNTIME=pydantic-ai
```

`live-up` adds `live.override.yaml`: init renders `infra/agentgateway/models/live.yaml` (claude-* models to Anthropic's API, `anthropic/*` to OpenRouter and `jev-1.16.0` to TypeSafe, plan 3.3) instead of `models/mock.yaml`, and the gateway's container, and no other, gets `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` and `TYPESAFE_API_KEY` from the environment of `make` (each may be empty when its route is not used). `live-test` removes the key from its own environment and checks that only the gateway holds it. The model is `MRG_MODEL` (`claude-haiku-5-5`); a run costs well under a cent for the example and a few cents for the Titanic data. Cost is metered from the gateway's access log (`gen_ai.usage.*`) and priced by the core's model catalog; a run is cancelled if it passes `MRG_LIVE_MAX_USD` (default `0.75`), and `MRG_LIVE_REPORT_DIR` keeps each run's report (`<domain>-<runtime>-<run id>.json`: the runtime, tokens, cost, model calls, turns, tool errors, gate exits, the visit path, the domain's outcome, and how the run's spans nest in Phoenix; record 0037 compares the two runtimes from these). `live-test` checks that the worker runs the runtime `MRG_RUNTIME` names. Bring the stack back up without the override (`make stack-up`) before the mock-based tests. The override also gives guard-service Jev at G1 in shadow mode, through the gateway's decisions listener with a token the engine writes to the `decision-token` volume and rotates every 5 s; the live test checks Jev answered (with `TYPESAFE_API_KEY` set) and that nothing was enforced on its verdicts (record 0028).

To measure a guard change before it enforces, bring the stack up with `shadow.override.yaml` added after `compose.yaml`: the same links, none enforcing, every verdict a span event in Phoenix (record 0028).
