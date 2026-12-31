# Getting started

This guide takes you from a fresh clone to a real agent run, then shows how to build a domain of your own. It describes the code as of 2026-12-31. If you want to know what each directory holds first, read the [codebase tour](codebase-tour.md).

- [Part 1: Run it](#part-1-run-it)
- [Part 2: Adapt it to your own domain](#part-2-adapt-it-to-your-own-domain)
- [Part 3: Swap the parts](#part-3-swap-the-parts)
- [Troubleshooting](#troubleshooting)

## Part 1: Run it

### What you need

- **Docker**, with Docker Compose v2. Docker Desktop on macOS works. Give it at least 8 GB of memory and about 15 GB of free disk for the images.
- **[uv](https://docs.astral.sh/uv/)** 0.11.21 or later. It installs Python 3.14 itself, so you don't need Python already installed.
- **make** and **git**.
- For real model runs, an **Anthropic API key**. Everything else runs on a mock model and costs nothing.

### 1. Install and check

```sh
git clone https://github.com/seanpritchard94/mr-governor.git
cd mr-governor
uv sync --all-packages
make build
```

`uv sync --all-packages` installs every project in the workspace into one `.venv`. `make build` runs the same checks as CI: lint, formatting, type checks, the import rules and the unit and contract tests. It needs no Docker and no network beyond the package download.

### 2. Start the stack

```sh
make stack-up
```

This builds every image, approves the tool-server images it just built into the stack's pinned tool catalog, compiles the gateway policy, and starts about a dozen containers: the engine, the agent-worker, agentgateway, guard-service, memory-service, Phoenix, a mock model provider and the research domain's web corpus, among others. The first build takes a while. Later builds reuse Docker's cache.

The stack serves one domain at a time, chosen with `MRG_DOMAIN`. The default is `example`, the document-research domain.

**The model is a mock.** It answers only from scripts that the compose tests load, so nothing is spent. A run you submit by hand on this stack fails at its first model call with "the mock script is exhausted". To see the stack work, run the scripted tests:

```sh
make stack-test
```

They drive runs through the real gateway, guard-service and tool servers, and check that every path the networks should deny is denied. On the example domain they take about 13 minutes on a laptop. The tests that need the data-science domain are skipped: run `make stack-up MRG_DOMAIN=data-science` and `make stack-test MRG_DOMAIN=data-science` for those.

### 3. Run the research agent on a real model

```sh
export ANTHROPIC_API_KEY=...        # your key; only the gateway's container receives it
make live-up MRG_DOMAIN=example
```

`make live-up` is `make stack-up` with the live model routes added. The key goes to the gateway's container only: the agent-worker never holds a provider key.

Every `mrg` command that talks to the engine needs the stack's CA and the operator's key, which `make stack-up` writes for you:

```sh
export MRG_CA_FILE=infra/certs/out/ca.crt
export MRG_OPERATOR_KEY_FILE=infra/compose/operator/mrg/operator.key
```

Then submit a run:

```sh
uv run mrg submit --follow --launch '{
  "corpus": "harbour-town",
  "question": "Why did the town change its water source in 2019?",
  "key_points": [{"id": "kp1", "phrasings": ["fertiliser runoff"], "sources": ["council-minutes-2019-03"]}]
}'
```

The launch options name the corpus (`infra/compose/datasets/research/harbour-town/`), the question, and the **key points**: the answer key the domain scores the answer against. Only the run's `library` tool server sees the key points. The agent never does.

`--follow` prints each event as it happens, then a summary. A run on Claude Haiku 5.5 (the default model) takes about a minute and costs under a cent. Here is the summary of a real run, shortened:

```
run run-20261231-003211-2e6e: terminal_success
  visit 0: Gather -> success (pruned)
  visit 1: Draft -> success (pruned)
  visit 2: Review -> needs_evidence (pruned)
  ...
  visit 6: Gather -> success
  visit 7: Draft -> success
  visit 8: Review -> success
  backtracks: 2, tool calls: 37, cost: $0.008387660
  outcome: {"answer": [{"evidence_ids": ["e1", "e2"], "text": "The town changed its water source in 2019 because nitrate levels ..."}, ...]}
```

Review sent the run back to Gather twice, because the answer didn't yet cover the key points. Each time, Gather found more evidence. "Pruned" marks visits that a backtrack superseded.

### 4. Look at what happened

```sh
uv run mrg status RUN_ID                       # the result
uv run mrg results RUN_ID --output results/    # the run's records and artifacts
```

`results/RUN_ID/records/` holds:
- `summary.json`, the run's result;
- `audit.jsonl`, every tool and model call, taken from the gateway's log rather than from the worker;
- `denials.json`, any call the gateway refused;
- `checkpoints.json`.

For the traces, open Phoenix at <https://localhost:6006>. Its certificate comes from the stack's own development CA, so your browser will warn you until you trust `infra/certs/out/ca.crt`. Each run is a trace with a span for every phase, model call and tool call.

### 5. Try the data-science domain

```sh
make stack-down
make live-up MRG_DOMAIN=data-science
uv run mrg submit --follow --launch '{"data_path": "/datasets/titanic"}' --param target_col=Survived
```

Datasets go in `infra/compose/datasets/`, which the stack copies into its datasets volume on every `up`, so a run names its data as `/datasets/<name>`. Only the samples there are tracked: git ignores anything you add. A Titanic run costs a few cents.

### 6. Stop the stack

```sh
make stack-down
```

Always do this after a live run, because the gateway's container holds your key while it runs.

## Part 2: Adapt it to your own domain

### First, decide whether you need a new domain

If your problem is a tabular machine-learning task, you may not need one: put your CSV in `infra/compose/datasets/<name>/` and run the data-science domain on it, as in step 5. `--param target_col=<column>` is the only parameter you must give: preflight infers the goal and picks a metric unless you pass `--param goal=...` or `--param metric=...` (the full set is `DsRunParameters` in `domains/data-science/src/governor_data_science/pack/config.py`).

Otherwise, a new domain is a new **domain pack**. The core needs no changes for it. That is the point of the design, and a test checks that the core stays free of domain names.

### Design it on paper

Answer these questions before you write code. They map one to one onto the parts of a pack.

| Question | Becomes |
|---|---|
| What are the stages of the work, and where may each go next, including backwards? | Phases and transitions in `lifecycle.yaml` |
| Which tools may each stage use? What should be impossible in each stage? | Roles in `lifecycle.yaml`, compiled into gateway policy |
| What tools does the agent need, and what state do they keep between calls? | Your tool server, built on `governor-mcp-kit` |
| What must be checked before any model is called, and what does the engine do between stages? | The engine policy (`preflight`, `on_phase_start`, `on_phase_end`, `finalize`) |
| How do you tell from tool results that work is getting better? | The progress signal: a score and a direction |
| What should stop or redirect a stage early? | Gates, which read structured tool results, never message text |
| What is worth remembering across runs? | The memory policy |
| What must never leave a run unscreened? | The output guard |
| What does a run produce? | The outcome builder (`domain_outcome`) |

### Build it

The research domain in [`domains/example`](../../domains/example/) is the reference pack. Its README has a table of every part and the file it lives in, so keep it open while you work. In what follows, `<name>` is your domain's id, in kebab case (such as `support-triage`).

1. **Create the project.**

   ```sh
   uv run python scripts/workspace.py new package domains/<name>
   ```

   This makes `domains/<name>` (distribution `governor-<name>`, module `governor_<name>`) from the template and regenerates the import rules. Then copy in the parts of `domains/example/src/governor_example/` you need, and rename `example` and `library` as you go.

2. **Write the lifecycle** (`lifecycle.yaml`). Declare:
   - the phases and their transitions;
   - one agent role per phase, listing its tools as `<target>/<tool>`;
   - one engine role (`kind: engine`) for the tools your engine policy calls;
   - the model tiers and the budgets;
   - a `domain_config` block for your own settings, validated by a Pydantic model you write (`config.py` in the example).

   The compose stack binds two model tiers, `fast` and `standard`, so use those names. A new tier needs an entry in the engine's `GOVERNOR_MODELS` in `infra/compose/compose.yaml`.

3. **Write the tool server.** Build it on `governor-mcp-kit`, as `library.py` and `server.py` are. Each run gets its own container, and its state lives in the kit's ledger.
   - Return structured content that your gates and policy can read, such as a score or a refusal code. A refusal is a normal result carrying a `refusal_code`, not an error.
   - Mark engine-only tools as such. No agent role may list them.
   - Add a `Dockerfile` (copy the example's, which runs `python -m governor_<name>.server`).
   - Add a `catalog.py` with the server's tool listing, registered under the `governor.tool_server` entry point. `mrg catalog approve --image` reads it to pin the image's tools.
   - Mark any tool with side effects you want screened as `risky` in the catalog.

4. **Write the pack.** A class that satisfies `governor_core.ports.domain.DomainPack` (see `pack.py`). It brings together:
   - the lifecycle;
   - the prompts (one file per phase in `prompts/`);
   - the gates (`gates.py`);
   - the engine policy (`policy.py`);
   - the progress signal (`progress.py`);
   - the memory policy (`memory.py`);
   - the output guard;
   - the decision-model questions (`questions.yaml`);
   - the outcome telemetry (`telemetry.py`).

   Register the pack in `pyproject.toml` under the `governor.domain` entry point, with your domain id as its name.

5. **Test it.** Add `tests/contract/test_domain_contract.py` running the testkit's `DomainPackContract`, as the example does. Add unit tests for the gates, policy and tool server, and an in-process run like `domains/example/tests/unit/test_run.py`, which drives the real engine, runtime and tool server behind the testkit's fake gateway with a scripted model.

6. **Wire it into the deployment.**
   - **Install the pack.** Add `governor-<name>` as a dependency, with a `[tool.uv.sources]` entry, to:
     - `services/engine/pyproject.toml` and `services/agent-worker/pyproject.toml`, which load the pack;
     - `apps/mrg-cli/pyproject.toml`, which compiles its policy.

     Then run `uv sync --all-packages`.
   - **Compile the gateway policy** with `make policy`. It writes `infra/agentgateway/policy/<name>/`, which you commit. `make build` fails while it is stale.
   - **Add the image build** to `infra/compose/compose.yaml`: a service under the `tools` profile, next to `ds-tools-image` and `notes-image`, that builds your Dockerfile as `mr-governor/<name>:${MRG_TAG:-dev}`.
   - **Approve the image.** Add `--image <target>=mr-governor/<name>:$(MRG_TAG)` to the `stack-catalog` target in the `Makefile`, so `make stack-up` approves your tool server's image.
   - **Add your data,** if any, under `infra/compose/datasets/`.

7. **Run it.**

   ```sh
   make build
   make live-up MRG_DOMAIN=<name>
   uv run mrg submit --follow --launch '{...your launch options...}'
   ```

   On the mock model, write a scripted scenario like those in `apps/mrg-cli/tests/compose/scenarios/`, so that `make stack-test` covers your domain without spending anything.

### Rules that will save you time

- **The agent never sees secrets.** Anything the agent mustn't know, such as an answer key, goes in the run's launch options. Only your tool server reads those.
- **Gates and policy read structured content only.** Never parse a tool's message text. Put what you need in the result's structured content.
- **Keep your domain's names out of shared code.** `packages/governor-core/tests/unit/test_domain_free.py` reads your lifecycle and fails if your phase, role, tool or target names appear in the core, the adapters, the services or the CLI. A change that seems to need the core to know about your domain usually means the core is missing a general hook, which is worth raising.
- **Third-party MCP servers run in their own container** and join runs as shared targets, as `fetch` does for the research domain. See [`infra/mcp-fetch`](../../infra/mcp-fetch/README.md) and the `shared_targets` in the engine's `GOVERNOR_LAUNCHER` setting in `compose.yaml`. A server that speaks only stdio gets a stdio-to-HTTP bridge in its container. Stdio never crosses a container boundary.

## Part 3: Swap the parts

Most parts are chosen by a `make` variable or a setting. Give the same values to `stack-up` (or `live-up`) and `stack-test`.

| To change | Set | Choices |
|---|---|---|
| The agent runtime | `MRG_RUNTIME` | `reference` (default), `pydantic-ai` |
| The model wire protocol | `MRG_WIRE` | `anthropic` (default, Messages), `openai` (Chat Completions, through OpenRouter on live runs). Reference runtime only: the Pydantic AI runtime always speaks Messages |
| The model | `MRG_MODEL` | Any model in `governor_core.model_catalog` that the gateway routes. The default is `claude-haiku-5-5`. |
| The domain | `MRG_DOMAIN` | `example` (default), `data-science`, or yours |
| Whether guards enforce | `infra/compose/shadow.override.yaml`, added after `compose.yaml` when you run `docker compose` yourself | Shadow mode: every guard link records its verdict in Phoenix and none enforces |

For example:

```sh
make live-up MRG_DOMAIN=data-science MRG_RUNTIME=pydantic-ai
```

Deeper swaps, such as the memory store or the guard chains, are adapter settings on each service in `infra/compose/compose.yaml`. The [compose README](../../infra/compose/README.md) documents every service, network, volume and setting.

To add a new implementation of a port, such as another model provider or memory store, create a project under `adapters/` with `scripts/workspace.py new package adapters/<name>`. Make it pass the port's contract suite from `governor-testkit`, and register it under the port's entry-point group. See [contributing](../contributing.md) for the rules every project follows.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A run fails at once with "the mock script is exhausted" | The stack is on the mock model. Use `make live-up` for a real model, or `make stack-test` for scripted runs. |
| `mrg` exits with code 2 and a 401, or can't verify a certificate | Export `MRG_CA_FILE` and `MRG_OPERATOR_KEY_FILE` (step 3). Their files come from `make stack-up`, under the stack's name (`mrg` by default). |
| `make stack-up` fails creating a network: the subnet is taken | Another network uses `10.231.0.0/24`, `10.231.1.0/24` or `10.231.2.0/24`. Set `MRG_NET_PREFIX`, `MRG_GUARD_NET_PREFIX` and `MRG_MEMORY_NET_PREFIX` to free prefixes. |
| `make stack-up` over a stack started before 2026-12-31 fails on the `memory` network | That network now has a fixed subnet, so one created earlier no longer matches. Run `make stack-down` once, then `make stack-up`. |
| A run fails with `CatalogDriftError` or `UnapprovedImageError` | A tool server's image or tools no longer match the pinned catalog, usually after rebuilding an image outside `make stack-up`. Run `make stack-catalog`, or `make stack-up` again. |
| A run in progress disappears after `docker compose up` | Each `up` rewrites the gateway's configuration and drops registered runs. Don't bring the stack up while a run is going. |
| `make build` fails on stale policy after a lifecycle change | Run `make policy` and commit `infra/agentgateway/policy/`. |
| Builds fail with "no space left on device" | Docker's disk is full. `docker system prune` frees old images and build cache. |
