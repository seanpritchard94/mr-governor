# governor-mrg-cli

`mrg` is the operator's command line for mr-governor. With it you submit a run to the engine, follow its events, cancel it and fetch its results; compile each domain's roles into gateway policy; approve tool servers into the pinned tool catalog; calibrate decision models; and import another system's history into memory. The run itself happens in the engine: `mrg` only talks to the engine's run API over HTTPS, or works offline.

## Where it fits

`mrg-cli` is an **app** (`apps/` in the [codebase tour](../../docs/guides/codebase-tour.md)). It runs on the operator's machine, not in a container, and it is the only client of the [engine's run API](../../services/engine/README.md#the-run-api) in normal use. It presents the operator's key, which the engine's operator routes require and which no long-running container but the engine holds ([record 0030](../../docs/decisions/0030-engine-api-operator-key.md)).

What it talks to, by command:

| Command | Talks to |
| --- | --- |
| `submit`, `status`, `events`, `cancel`, `results`, `memory import` | the engine's run API, with the operator key |
| `catalog approve --live` | the engine (`GET /catalog/tools`), with the operator key |
| `catalog approve --image` | the local Docker daemon, through the `docker` command |
| `policy compile` | nothing: offline, from the installed domain packs |
| `decisions calibrate` | Phoenix (`--phoenix`), or a decision model through the gateway (`--labels` with `--client`) |

It replaces the `governor` command in GOVERNOR's `runner.py`, the system mr-governor replaces.

## Using it

Run it through uv from the repository root. The Makefile targets (`make stack-up`, `make policy` and so on) call it for you; see [getting started](../../docs/guides/getting-started.md).

```sh
export MRG_CA_FILE=infra/certs/out/ca.crt                              # the stack's development CA
export MRG_OPERATOR_KEY_FILE=infra/compose/operator/mrg/operator.key   # made by make stack-up
uv run mrg submit --launch '{"corpus": "harbour-town", "question": "Why did the town change its water source in 2019?", "key_points": [{"id": "kp1", "phrasings": ["fertiliser runoff"], "sources": ["council-minutes-2019-03"]}]}' --follow
uv run mrg submit --launch '{"data_path": "/datasets/sample-classification"}' \
    --param target_col=churned --no-resume --follow
uv run mrg status RUN_ID
uv run mrg results RUN_ID --output results/   # records/ and artifacts/ under results/RUN_ID/
```

### Environment variables

`mrg` reads three, each overridden by an option where one exists:

| Variable | Option | Default | Meaning |
| --- | --- | --- | --- |
| `MRG_ENGINE_URL` | `--engine` | `https://localhost:8443` | The engine's run API (the compose stack's engine on the host's loopback) |
| `MRG_CA_FILE` | `--ca-file` | the system store | The CA bundle that verifies the engine (the compose stack's `infra/certs/out/ca.crt`) |
| `MRG_OPERATOR_KEY_FILE` | none | unset | A file holding the operator's key (the compose stack's `infra/compose/operator/<MRG_STACK>/operator.key`) |

`--engine` and `--ca-file` go before the subcommand: `mrg --engine https://host:8443 status RUN_ID`. Every command that calls the engine needs the operator key; `catalog approve` needs it only with `--live`, and `policy compile` and `decisions calibrate` need none.

### Commands

Every subcommand, as `cli.py`'s argument parser defines it:

| Command | What it does |
| --- | --- |
| `mrg submit` | Submit a run (`POST /runs`) |
| `mrg status RUN_ID` | Show a run's status, and its result once finished |
| `mrg events RUN_ID` | Follow a run's events from its start until it ends, then print its summary |
| `mrg cancel RUN_ID` | Cancel a run |
| `mrg results RUN_ID [--output DIR]` | Show a run's result, and with `--output` download its records and artifacts under `DIR/RUN_ID/` |
| `mrg memory import RESULTS_DIR...` | Import finished GOVERNOR runs as memories (`POST /memory/imports`) |
| `mrg policy compile` | Compile each domain's roles into agentgateway policy, offline |
| `mrg catalog approve --catalog FILE` | Approve tool-server images and live targets into the pinned tool catalog (its only writer) |
| `mrg decisions calibrate` | Fit a calibration record for one question version and one model |

### `submit`

| Option | Meaning |
| --- | --- |
| `--run-id ID` | The run's id (generated when omitted) |
| `--launch JSON`, `--launch-file FILE` | The run's launch options, a JSON object (one or the other). The domain's tool server reads them, for example ds-tools' `data_path` |
| `--params JSON`, `--param KEY=VALUE` | Run parameters for the domain's preflight (`target_col`, `goal`, `metric`, ...). A `--param` value that parses as JSON is sent as JSON, otherwise as text. `--param` is repeatable and adds to `--params` |
| `--model TIER=MODEL` | Bind a model tier for this run (repeatable) |
| `--no-resume` | Start fresh even when a matching checkpoint exists. A submit resumes by default, as GOVERNOR's `--resume` did |
| `--restart-from PHASE` | Restart from that phase's boundary (not with `--no-resume`) |
| `--follow` | Print each event (`<kind> <json>`) until the run ends, then its summary |

### `results`

Results come from the engine's `GET /runs/{run_id}/files/{records|artifacts}`, read from the run store, so `mrg results RUN_ID --output DIR` still fetches the files of a run an earlier engine process finished (without its summary, which only the process that ran it holds). Checkpoints are never served. Artifacts the output guard has not cleared are skipped with a message, and the records still come.

### `memory import`

Gives mr-governor GOVERNOR's history ([record 0044](../../docs/decisions/0044-memory-backfill.md)). Each argument is one finished run's `results/<run>/` directory, all on the same data; `--launch` (or `--launch-file`) names that data in the stack's datasets volume:

```sh
uv run mrg memory import ~/git/GOVERNOR/results/2026-04-19-13-07-46-Titanic-Dataset \
    --launch '{"data_path": "/datasets/titanic"}'
```

`mrg` sends each directory's `.json` and `.jsonl` files (it only reads them) to the engine. The engine launches ds-tools on the data for the run's memory scope, and the domain's memory policy turns the files into facts, which go through the engine's outbox to memory-service (redacted and triaged there) under `governor-<run>`. Importing a run again stores nothing new. `--params` and `--param KEY=VALUE` override the inspection's parameters, such as `dataset_id`.

### `policy compile`

Resolves every installed domain pack's lifecycle the way the engine does and writes the compiled gateway policy under `OUT/<domain>/`. When every domain is compiled it also writes `OUT/model-catalog.json`, the gateway's cost configuration, from the core's model catalog.

| Option | Meaning |
| --- | --- |
| `--out DIR` | Where to write (default `infra/agentgateway/policy`) |
| `--domain NAME` | Only this domain (repeatable) |
| `--check` | Write nothing; exit 1 if a checked-in file is stale (`make policy-check`, which CI runs) |
| `--catalog FILE` | Also check that the pinned tool catalog approves every tool a compiled role names |

`make policy` runs it with the defaults. Never edit the compiled files by hand.

### `catalog approve`

Updates one catalog file and keeps every target it is not told to approve. It prints what changed, tool by tool, and replaces the file atomically ([record 0022](../../docs/decisions/0022-pinned-tool-catalog.md)).

| Option | Meaning |
| --- | --- |
| `--catalog FILE` | Required. The catalog file to update |
| `--image TARGET=REF` | Approve a per-run image (repeatable). `REF` is resolved to its image id on the local Docker daemon, and the image is listed offline by running its list-tools entrypoint with no network, a read-only root and no capabilities |
| `--live` | Approve every other target, as the engine lists it through the gateway. A live target it no longer lists is dropped |
| `--first-party TARGET` | With `--live`: a live target that is first-party (repeatable). Others are third-party, and the engine rechecks them at every phase visit |
| `--check` | Write nothing; exit 1 if the catalog would change |

### `decisions calibrate`

Fits a calibration record and writes `<out>/<question ref>__<model>.yaml`. The record is `calibrated` when each label has at least 20 examples (and `--provisional` is not given), else `provisional`. Calibrate the decision model and the judge separately, once per model. The question catalog is the core's plus every installed domain pack's.

| Option | Meaning |
| --- | --- |
| `--question NAME@vN` | Required. The question version |
| `--model MODEL` | Required. The exact model id the record is for |
| `--adverse READING` | Required. How answers read as adverse: `when:false`, or `options:A,B` |
| `--out DIR` | Required. The directory to write the record in |
| `--labels FILE`, `--client JSON` | Labelled examples (JSON lines of `{"text", "adverse", "note"}`) asked of a `governor.decisions` adapter through the gateway. Paid: one call per line |
| `--phoenix URL`, `--use USE` | Instead of `--labels`: read a use's decision spans from Phoenix, labelled by people with an annotation, publish them as a Phoenix dataset and fit on it |
| `--phoenix-ca FILE`, `--project NAME`, `--label NAME`, `--dataset-name NAME` | Phoenix's CA bundle, project (`governor`), the annotation holding the label (`adverse`), and the dataset to create |
| `--max-fpr`, `--max-miss` | The false positive and miss rate targets (0.05 each) |
| `--provisional`, `--basis TEXT` | Mark the record provisional; set its basis text (generated when omitted) |

The client talks to the gateway's LLM listener, which holds the provider key; `mrg` never holds one.

### Exit codes

| Code | When |
| --- | --- |
| 0 | The command worked. For `--follow`, `events`, `status` and `results`: the run, if it has ended, ended in success (`status` of a running run is 0) |
| 1 | The run did not succeed, or the engine could not write one of its records (`records not written`, [record 0031](../../docs/decisions/0031-audit-before-finished.md)). Also: `results` of a run still running or auditing; `memory import` when an inspection halted (for example `target_not_found`: the launch options name other data) or found no scope; `policy compile --check` with a stale file, or a catalog that does not approve a role's tools; `catalog approve --check` when the catalog would change |
| 2 | A usage error, a missing or empty operator key, a CA file that cannot be loaded, or an engine that refused or could not be reached |

## Extension points

`mrg` has no adapter settings of its own, but several commands discover what is installed in its environment through entry points:

- **Domain packs** (`governor.domain`): `policy compile` and `decisions calibrate` read every installed pack. A new domain becomes compilable once its package is a dependency of this project (as `governor-example` and `governor-data-science` are).
- **Decision clients** (`governor.decisions`): `decisions calibrate --client` builds any installed adapter by name; `decisions-api`, `decisions-keys` and `llm-judge` are installed. `llm-judge` also needs a `governor.model` adapter (such as `llm-anthropic`), which mrg-cli does not depend on: it is there in the workspace (`uv sync --all-packages`), but not in a standalone install.
- **The policy compiler** is agentgateway's (`AgentgatewayPolicyCompiler` from [`gateway-agentgateway`](../../adapters/gateway-agentgateway/)), named in `policy.py`. A different gateway would need its own `PolicyCompiler` (the port in `governor_core.ports.policy_compiler`, contract suite `contracts/policy_compiler.py` in [`governor-testkit`](../../packages/governor-testkit/)) and a change here.

## Tests

```sh
uv run pytest apps/mrg-cli/tests/unit
```

| Layer | Where | How to run |
| --- | --- | --- |
| Unit | `tests/unit/` | Drives `mrg` against the engine's real run API in process. No network |
| Policy | `tests/policy/` | `make policy-test`: the compiled policy in a real agentgateway container. Needs Docker |
| Compose | `tests/compose/` | `make stack-up`, then `make stack-test`: scripted runs and the security suite through the whole stack on the mock model |
| Live | `tests/live/` | `make live-smoke`: one run per domain on a real model. Needs a provider key and costs a few cents. `test_live_phoenix_calibration.py` is skipped unless `MRG_PHOENIX_LIVE_URL` is set |

Without their environment switches (`MRG_POLICY=1`, `MRG_COMPOSE=1`, `MRG_LIVE=1`, which the Makefile sets), the policy, compose and live tests are skipped.

## Learn more

- [The engine's run API](../../services/engine/README.md#the-run-api)
- [The compose stack](../../infra/compose/README.md), which `mrg` drives
- Decision records: [0014](../../docs/decisions/0014-policy-compiler.md) (the policy compiler), [0022](../../docs/decisions/0022-pinned-tool-catalog.md) (the pinned tool catalog), [0030](../../docs/decisions/0030-engine-api-operator-key.md) (the operator key), [0031](../../docs/decisions/0031-audit-before-finished.md) (audit before finished), [0035](../../docs/decisions/0035-decision-policies-and-calibration.md) (calibration), [0044](../../docs/decisions/0044-memory-backfill.md) (importing history)
