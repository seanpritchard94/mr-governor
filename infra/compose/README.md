# infra/compose

The whole mr-governor stack in one `compose.yaml`: the engine, the agent-worker, agentgateway, guard-service, memory-service, the mock model provider, Phoenix, Mem0, and the research domain's `fetch` and `corpus-web`, with each run's tool servers started by the engine. It is how you run mr-governor locally, and how the compose and live test layers run. This README is the stack's operations manual. Described as of 2026-12-31.

## Where it fits

This is infrastructure, not a Python project. Each Python service is built from its own project's `Dockerfile` (`services/*`, `domains/*`); the non-Python parts have their own directories under `infra/`. This directory wires them together: networks, volumes, settings and start order. Only the `Makefile` targets and `docker compose` touch it.

One stack serves one domain (`MRG_DOMAIN`). The gateway checks every MCP and LLM request's token against the engine's JWKS and enforces the domain's compiled roles, run binding and call limits ([decision record 0018](../../docs/decisions/0018-gateway-enforcement.md)). By default every model call goes to the mock provider, so nothing is spent.

```mermaid
flowchart LR
  cli["mrg (host)"] -->|"HTTPS :8443, operator key"| engine
  engine -->|"phase visits"| worker["agent-worker"]
  engine -->|"Docker Engine API"| docker[("docker.sock")]
  engine -->|"admin socket; MCP (engine role)"| gw["agentgateway"]
  worker -->|"MCP :3443, LLM :4443"| gw
  gw -->|"per run"| tools["ds-tools or library<br/>(one container per run)"]
  gw -->|"provider key"| mock["mock-llm"]
  gw <-->|"hooks"| guard["guard-service"]
  gw --> mem["memory-service"]
  mem -->|"triage, Decisions :6443 (live)"| gw
  mem --> mem0["mem0"]
  gw -->|"brokered key"| fetch["fetch"]
  fetch --> web["corpus-web"]
  engine & worker & gw -->|"OTLP"| phoenix
```

### Services

| Service | What it is | Reached on |
|---|---|---|
| `init` | A one-shot container, run as root before everything else on every `up` (`init.sh`). It makes the development CA and certificates ([`infra/certs`](../certs/README.md)); prepares the run-store, datasets, signing-key, call-log, memory, outbox and decision-token volumes (guard-service's and memory-service's); renders the gateway's configuration with a fresh session key and the domain's compiled policy; writes the gateway's trust bundle (system CAs plus the stack CA); and makes, once per volume, the access-log key (gateway and engine only), the operator key (engine only, copied to `infra/compose/operator/<MRG_STACK>/` for `mrg`) and the `fetch` target's brokered key. | nothing (`network_mode: none`) |
| `engine` | The run API, the workflow engine and the Docker launcher ([`services/engine`](../../services/engine/)). It alone holds the Docker socket, the run-store volume, the gateway's admin socket, the signing keys and the operator key. It serves the JWKS the gateway checks tokens against, and receives the gateway's access log (`POST /v1/logs`), which becomes its call log (on the `call-log` volume) and the source of each run's audit log. Its memory outbox (SQLite) is on the `outbox` volume. | `https://localhost:8443` on the host's loopback |
| `agent-worker` | Runs one phase visit per request with the runtime `MRG_RUNTIME` selects ([`services/agent-worker`](../../services/agent-worker/)). It holds no provider key and no other credential. | `control` |
| `agentgateway` | MCP on 3443 (one endpoint per run, `/runs/<run_id>/mcp`, plus the shared `/mcp`), the LLM listener on 4443, both on its fixed `control` address only, the decisions listener on 5443 on its fixed `guard` address only, and the memory-decisions listener on 6443 on its fixed `memory` address only. It holds the provider keys. Every model call, tool call and `tools/list` answer goes to guard-service first, failing closed. See [`infra/agentgateway`](../agentgateway/README.md). | `control`, `provider`, `telemetry`, `guard`, `memory`, `fetch`, and each run's own network |
| `guard-service` | The guard chains ([`services/guard-service`](../../services/guard-service/)): the gateway's guardrail webhook (8443) and MCP guardrail hook (gRPC, 9443), the engine's provenance API, and the screening API that memory-service (G5) and the engine (G6) call. G1's and G2's deterministic links enforce; the rest record verdicts in shadow mode ([decision record 0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md)). It compares every `tools/list` but the engine's own with the pinned catalog (G7), and sends a span per screening to Phoenix. | `guard`, `guard-telemetry`, `memory-guard` |
| `memory-service` | Learned memory ([`services/memory-service`](../../services/memory-service/README.md)): `recall_memory` and `remember`, each call's forwarded token checked against the engine's JWKS, every write redacted by Presidio and screened at G5. The gateway serves it on `/mcp`, where the engine primes phases and its outbox delivers facts, and as the shared target `memory` on the endpoint of every run whose domain calls it. It writes to the file-system store (`memory` volume) and to Mem0, during the migration to Mem0. | `memory`, `memory-guard`, `mem0-store` |
| `mem0` | The Mem0 server memory-service writes to ([`infra/mem0`](../mem0/README.md)), included from `infra/mem0/compose.yaml`. | `mem0-store`, from memory-service only |
| `mock-llm` | The default model provider: Anthropic's Messages API and OpenAI's Chat Completions API, answered from one script ([`infra/mock-llm`](../mock-llm/README.md)). Its control API is for the tests. | `provider`; control on `127.0.0.1:18080` |
| `phoenix` | Traces and evaluations ([`infra/phoenix`](../phoenix/README.md)), included from `infra/phoenix/compose.yaml`. | `telemetry`, `guard-telemetry`; UI on `https://localhost:6006` |
| `fetch` | The research domain's third-party MCP target, the MCP project's `fetch` server behind a proxy that checks the gateway's brokered key ([`infra/mcp-fetch`](../mcp-fetch/README.md)). Shared: the launcher joins it to the endpoint of each run whose domain calls it, so data-science runs never get it. It may fetch only from `corpus-web`. | `fetch`, from the gateway only |
| `corpus-web` | The corpora under `datasets/research/` over HTTPS, read-only ([`infra/corpus-web`](../corpus-web/README.md)): the research domain's "outside world". | `sources`, from `fetch` only |
| tool servers | One container per run, `mrg-<target>-<run_id>`, started and removed by the engine's launcher from `mr-governor/ds-tools:<tag>` or `mr-governor/example:<tag>`. Compose only builds these images (`ds-tools-image` and `notes-image`, under the `tools` profile). | the gateway only, on a network of their own |

Start order: `init`; then guard-service and the engine (healthy); then the gateway, which needs the engine's JWKS and access-log endpoint and guard-service's hooks; then the worker.

### Networks

Each container gets only the routes it needs. `make stack-test` checks every denied path from inside the containers' own network namespaces (`test_the_networks_deny_every_path_but_the_gateways` in `apps/mrg-cli/tests/compose/test_stack.py`).

| Network | Members | Why |
|---|---|---|
| `control` | engine, agent-worker, agentgateway | The worker's only route to the gateway and the engine. Internal, with a fixed subnet (`${MRG_NET_PREFIX}.0/24`, default `10.231.0.0/24`), so the gateway has a fixed address there (`.10`) for its MCP and LLM listeners to bind to. |
| `telemetry` | phoenix, engine, agent-worker, agentgateway | The span exporters. Internal. The gateway listens on nothing here. |
| `guard-telemetry` | guard-service, phoenix | guard-service's spans, on a network of their own because the worker is on `telemetry`. Internal. |
| `provider` | agentgateway, mock-llm | The gateway's route to the model provider. Not internal: a live run reaches the real providers from here. The gateway listens on nothing here. |
| `mrg-<target>-<run_id>` | that run's tool server, agentgateway | Made by the launcher for each launch and removed with it. Internal. The gateway listens on nothing here, so a tool server can reach no gateway port, no other service, no other run's tool server and no internet. |
| `guard` | guard-service, agentgateway, engine | guard-service's callers: the gateway's hooks and the engine (provenance registrations and G6). Not the worker. Internal, with a fixed subnet (`${MRG_GUARD_NET_PREFIX}.0/24`, default `10.231.1.0/24`) so the gateway's decisions listener binds to its address there (`.10`) and nowhere else. |
| `memory` | memory-service, agentgateway, engine | memory-service's callers (the gateway) and the engine, whose JWKS it reads. Internal, with a fixed subnet (`${MRG_MEMORY_NET_PREFIX}.0/24`, default `10.231.2.0/24`) so the gateway's memory-decisions listener, for memory-service's triage, binds to its address there (`.10`); the gateway listens on nothing else here. The engine can reach memory-service directly (review queue 4.1 item 9). |
| `memory-guard` | memory-service, guard-service | G5: memory-service reaches guard-service's screening API without joining `guard`, where the gateway's decisions listener is. Internal. |
| `mem0-store` | memory-service, mem0 | Mem0's only caller. Internal. |
| `fetch` | agentgateway, fetch | The gateway's route to the shared `fetch` target. Internal; the gateway listens on nothing here. |
| `sources` | fetch, corpus-web | `fetch`'s only route out, to the one host it may fetch from. Internal. |
| `engine-edge`, `phoenix-edge` | the engine; Phoenix | Their own, only so Docker can publish their ports on the host's loopback (Docker publishes no port through an internal network). |

The gateway's admin API has no authentication, so no network reaches it: it is a Unix socket in the `gateway-admin` volume, which only the gateway and the engine mount. The socket's directory belongs to the engine's group (10001, setgid) and the gateway makes the socket with umask 007, so the socket is open to the engine and closed to everyone else. The gateway's metrics and readiness ports listen on its loopback only.

What the networks do not separate: the worker reaches all of Phoenix's port 6006 (UI and REST API as well as OTLP), because Phoenix serves them on one port; and every route of the engine's API, not only the ones the worker needs. The engine closes the rest itself: every route but health, the JWKS, token refresh and the access log answers only the operator's key, which no container but the engine mounts, so the worker cannot submit, cancel, watch or read any run ([decision record 0030](../../docs/decisions/0030-engine-api-operator-key.md); a compose test probes each route from the worker's container).

### Volumes

| Volume | Holds | Mounted by |
|---|---|---|
| `<MRG_STACK>-certs` | The CA and one directory per service. | Every service, each its own directory and `ca/` only; launched tool servers get `tool-server/`. |
| `<MRG_STACK>-runstore` | `runstore-fs`'s trees: run records, artifacts and checkpoints, owned by uid 10001. | The engine; each launched tool server gets its own run's directories. |
| `<MRG_STACK>-datasets` | A copy of `datasets/` (and the parity suite's datasets under `parity/`), made by `init` on every `up`. | Read-only at `/datasets` in each launched tool server; `research/` in corpus-web. |
| `gateway-config` | The gateway's rendered, writable configuration. | init, agentgateway |
| `gateway-admin` | The admin API socket and the access-log key. | init, agentgateway, engine |
| `engine-keys` | The engine's signing keys (`identity-local`). They persist, so tokens and the JWKS survive an engine restart. | init, engine |
| `call-log` | The engine's record of the gateway's calls. | init, engine |
| `outbox` | The engine's memory outbox, so facts waiting for memory-service survive a restart. | init, engine |
| `operator-key` | The operator's key. Remove the volume to rotate it. | init, engine |
| `memory` | memory-service's file-system store. | init, memory-service |
| `fetch-key` | The `fetch` target's brokered key. | init, agentgateway, fetch |
| `decision-token` | guard-service's token for the decisions listener, which the engine writes and rotates. init removes a token older than a minute, which has expired. | init; engine and guard-service only with `live.override.yaml` |
| `memory-decision-token` | memory-service's token for the memory-decisions listener, the same way. | init; engine and memory-service only with `live.override.yaml` |
| `phoenix-data`, `mem0-data` | Phoenix's database; Mem0's Qdrant files and history. | phoenix; mem0 |

The first three are named after the stack because the launcher mounts them into launched containers by name. So two stacks can share a Docker host when each has its own `MRG_STACK`, `MRG_TAG`, `MRG_NET_PREFIX`, `MRG_GUARD_NET_PREFIX`, `MRG_MEMORY_NET_PREFIX` and host ports.

### TLS

Every hop between containers is HTTPS, verified against the development CA. The launched tool servers share one certificate, for `tool-server.mrg.internal`, and the gateway verifies them against that name (`backendTLS.hostname` in the launcher's `target_policies`) rather than against each container's network alias, so the certificate does not depend on the run id. The engine's certificate also covers `localhost`, for `mrg` on the host, which trusts `infra/certs/out/ca.crt` (copied there by `init`).

## Using it

```sh
make stack-up                          # build and start the stack for the example domain
make stack-test                        # scripted runs through the stack
make stack-up MRG_DOMAIN=data-science  # the same stack, serving data science
make stack-test MRG_DOMAIN=data-science
make stack-down
```

Give `stack-test` the same variables you gave `stack-up`.

### What `make stack-up` does

1. Builds every image, the tool servers' too (`--profile tools build`).
2. Approves the tool-server images it has just built into the stack's pinned tool catalog, `infra/compose/catalog/<MRG_STACK>/catalog.json` (`make stack-catalog`: `mrg catalog approve --image`, which lists each image's tools offline and records its id). The approval is image-only, so a live target's entry is kept.
3. Checks that the catalog approves every tool the domain's roles name (`mrg policy compile --check --catalog`).
4. Starts the stack and waits until every health check passes.
5. Approves the live targets from the engine's listing of the gateway's shared endpoint, with the operator's key (`mrg catalog approve --live --first-party memory`): memory-service, first-party, and `fetch`, third-party.

The engine and guard-service mount the catalog's directory read-only. The launcher starts only the image digests the catalog approves, and preflight fails a run whose tools differ from it. To re-approve live targets by hand, run `mrg catalog approve --live` against the running engine with `MRG_OPERATOR_KEY_FILE=infra/compose/operator/<MRG_STACK>/operator.key`. Plain `docker compose up` also works once the catalog file is in place.

### Settings

| Variable | Default | What it sets |
|---|---|---|
| `MRG_DOMAIN` | `example` | The domain pack the engine and the worker serve, and the compiled policy the gateway loads. |
| `MRG_RUNTIME` | `reference` | The worker's agent runtime, a `make` variable: `reference`, or `pydantic-ai`, which adds `runtime-pydantic-ai.yaml` and sets the worker's `GOVERNOR_RUNTIME`. |
| `MRG_WIRE` | `anthropic` | The worker's wire protocol, a `make` variable: `anthropic` selects the `llm-anthropic` adapter (Messages) and `openai` the `llm-openai` adapter (Chat Completions). It also picks `MRG_MODEL`'s default. It applies to the reference runtime only: the Pydantic AI runtime ignores the worker's `GOVERNOR_MODEL` and always speaks Messages, so keep `MRG_WIRE=anthropic` with `MRG_RUNTIME=pydantic-ai`. |
| `MRG_MODEL` | `claude-haiku-5-5` (`anthropic/claude-haiku-5.5` with `MRG_WIRE=openai`) | The model bound to every tier (`fast` and `standard`); each domain uses the tiers its lifecycle declares. It must be in the core's model catalog, which prices it, and the gateway must route it on the worker's wire. |
| `MRG_PROVIDER_KEY`, `MRG_OPENAI_PROVIDER_KEY` | `mock-provider-key`, `mock-openai-provider-key` | The dummy provider keys the gateway holds and the mock checks. Never a real key: the mock gets it too. |
| `MRG_ENGINE_PORT` | `8443` | The engine's port on the host's loopback. |
| `MRG_MOCK_LLM_CONTROL_PORT` | `18080` | The mock's control port on the host's loopback. |
| `PHOENIX_HOST_PORT` | `6006` | Phoenix's port on the host's loopback. |
| `MRG_DOCKER_GID` | read from the socket | The group the engine joins to use the Docker socket (0 on Docker Desktop). |
| `MRG_STACK` | `mrg` | The compose project, and the prefix of the volumes the launcher mounts by name. |
| `MRG_TAG` | `dev` | The tag of the stack's images (`mr-governor/<name>:<tag>`). |
| `MRG_NET_PREFIX` | `10.231.0` | The first three octets of the `control` network's /24. Change it if the subnet is taken on your machine. |
| `MRG_GUARD_NET_PREFIX` | `10.231.1` | The same for the `guard` network; it must differ from `MRG_NET_PREFIX`. |
| `MRG_MEMORY_NET_PREFIX` | `10.231.2` | The same for the `memory` network; it must differ from both. |

Each service's adapters are chosen by its `GOVERNOR_*` settings in `compose.yaml` (for example `GOVERNOR_STORE` on memory-service, `GOVERNOR_CHAINS` on guard-service, `GOVERNOR_LAUNCHER` and `GOVERNOR_MODELS` on the engine). Each service's README documents its settings.

### Submitting runs

```sh
export MRG_CA_FILE=infra/certs/out/ca.crt
export MRG_OPERATOR_KEY_FILE=infra/compose/operator/mrg/operator.key   # the stack's MRG_STACK
uv run mrg submit --launch '{"corpus": "harbour-town", "question": "Why did the town change its water source in 2019?", "key_points": [{"id": "kp1", "phrasings": ["fertiliser runoff"], "sources": ["council-minutes-2019-03"]}]}' --follow
uv run mrg submit --launch '{"data_path": "/datasets/sample-classification"}' --param target_col=churned --follow
```

On the mock stack a run needs a script: the mock answers from the script loaded last (`PUT http://127.0.0.1:18080/_mock/script`, as the scenarios in `apps/mrg-cli/tests/compose/scenarios/` do), one turn per model call, on either wire protocol. For a real model, use the live stack below.

Datasets go in `datasets/`. Git tracks only the shipped ones (`research/harbour-town`, `sample-classification` and `titanic`); see [its README](datasets/README.md). `init` copies them into the datasets volume on each `up`, and a run names them under `/datasets`.

`init` runs again on every `up` and rewrites the gateway's configuration, which drops any run registered on it. Do not `up` while a run is going.

### Live runs

One run per domain on a real model, through the whole stack and the real gateway: the example question, and the Titanic data (`datasets/titanic`, target `Survived`).

```sh
ANTHROPIC_API_KEY=... make live-smoke                     # both domains, then stack-down
make live-up MRG_DOMAIN=example                           # or one domain at a time
make live-test MRG_DOMAIN=example
make live-up MRG_DOMAIN=example MRG_RUNTIME=pydantic-ai   # the Pydantic AI runtime
make live-test MRG_DOMAIN=example MRG_RUNTIME=pydantic-ai
```

`live-up` needs `ANTHROPIC_API_KEY` and adds `live.override.yaml`:

- `init` renders `infra/agentgateway/models/live.yaml` (`claude-*` to Anthropic, `anthropic/*` to OpenRouter and `jev-1.16.0` to TypeSafe) instead of `models/mock.yaml`.
- The gateway's container, and no other, gets `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` and `TYPESAFE_API_KEY` from the environment of `make`. The last two may be empty when their routes are not used.
- guard-service gets Jev at G1, in shadow mode, through the gateway's decisions listener, with a token the engine writes to the `decision-token` volume and rotates every 5 seconds.
- memory-service turns on triage (advisory, Jev only) through the gateway's memory-decisions listener, with a token the engine writes to the `memory-decision-token` volume the same way.

`live-test` removes the keys from its own environment and checks that only the gateway holds them, that the worker runs the runtime `MRG_RUNTIME` names, and (with `TYPESAFE_API_KEY` set) that Jev answered guard-service's classifier, with nothing enforced on its verdicts, and memory-service's triage. The model is `MRG_MODEL`. A run costs well under a cent for the example and a few cents for the Titanic data. Cost is metered from the gateway's access log and priced by the core's model catalog; a run is cancelled if it passes `MRG_LIVE_MAX_USD` (default `0.75`). `MRG_LIVE_REPORT_DIR` keeps each run's report (`<domain>-<runtime>-<run id>.json`: the runtime, tokens, cost, model calls, turns, tool errors, gate exits, the visit path, the domain's outcome and how the run's spans nest in Phoenix).

Bring the stack back up without the override (`make stack-up`) before the mock-based tests. In CI the live smoke test runs nightly when `main` has moved, and on demand (`.github/workflows/live.yml`, with the repository secret `ANTHROPIC_API_KEY`).

### Shadow mode

To measure a guard change before it enforces, add `shadow.override.yaml` after `compose.yaml`: the same guard links, none enforcing, every verdict a span event in Phoenix ([decision record 0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md)).

```sh
docker compose -f infra/compose/compose.yaml -f infra/compose/shadow.override.yaml up --detach --wait
```

## Extension points

- **Override files.** Changes that belong together go in an override file added after `compose.yaml`, as `live.override.yaml`, `shadow.override.yaml` and `runtime-pydantic-ai.yaml` do. Phoenix and Mem0 are included with their own overrides (`phoenix.override.yaml`, `mem0.override.yaml`) for the stack's certificates.
- **Swap an adapter.** Change the service's `GOVERNOR_*` selection, such as memory-service's `GOVERNOR_STORE` (`fs` or `mem0`) or the worker's `GOVERNOR_MODEL`. The adapter must be installed in that service's image.
- **Add a domain.** Install the pack in the images that load it: add `governor-<name>` as a dependency (and a `[tool.uv.sources]` workspace entry) to `services/engine/pyproject.toml`, `services/agent-worker/pyproject.toml` and `apps/mrg-cli/pyproject.toml`, then `uv lock`. Add its tool-server image as a service under the `tools` profile (next to `ds-tools-image` and `notes-image`), add `--image <target>=mr-governor/<name>:$(MRG_TAG)` to the `stack-catalog` target in the `Makefile`, compile its policy with `make policy`, and bring the stack up with `MRG_DOMAIN=<name>`. [Getting started, Part 2](../../docs/guides/getting-started.md#part-2-adapt-it-to-your-own-domain) covers the whole path.
- **Add a model tier.** Add it to the engine's `GOVERNOR_MODELS`.
- **Add a shared or third-party MCP server.** Follow [`infra/mcp-fetch`](../mcp-fetch/README.md): its own container and internal networks, a brokered key from `init`, and an entry in the launcher's `shared_targets`.
- **Add a service.** Give it a certificate in [`infra/certs`](../certs/README.md), only the networks it needs (internal unless it must reach outside), and a health check, and make the services that call it depend on it being healthy.

## Tests

- `make stack-test`: the compose layer, against the running stack (`MRG_COMPOSE=1 pytest -m compose`). It runs `apps/mrg-cli/tests/compose` (scripted runs for each domain, the security checks, network isolation, memory, `fetch`, wire protocols) and the parity suite's compose layer (`domains/ds-tools/tests/parity`). On `MRG_RUNTIME=pydantic-ai` it also checks the worker's tool spans nest under the engine's phase spans in Phoenix.
- `make live-test` and `make live-smoke`: the live layer (`apps/mrg-cli/tests/live`). Needs a provider key and spends a little money.
- `make policy-test`: the compiled gateway policy in a real agentgateway container (`apps/mrg-cli/tests/policy`). Needs Docker.
- `uv run pytest infra/tests`: the certificate script and the rendered gateway configuration, with no stack running.

## Learn more

- [Decision record 0009](../../docs/decisions/0009-compose-stack.md): the compose stack
- [Decision record 0012](../../docs/decisions/0012-network-isolation.md): network isolation
- [Decision record 0018](../../docs/decisions/0018-gateway-enforcement.md): gateway enforcement
- [Decision record 0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md): shadow mode and enforcement
- [Decision record 0030](../../docs/decisions/0030-engine-api-operator-key.md): the operator key
- [Decision record 0046](../../docs/decisions/0046-research-tool-servers.md): `fetch` and `corpus-web`
- [Codebase tour](../../docs/guides/codebase-tour.md#follow-one-run-through-the-code): one run, step by step
