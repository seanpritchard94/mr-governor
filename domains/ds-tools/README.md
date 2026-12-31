# governor-ds-tools

The data-science domain's MCP tool server: more than 70 tools for loading, cleaning, feature engineering, modeling, tuning and evaluating tabular data, ported from GOVERNOR and served as native MCP tools over HTTPS, one container per run.

It is a project of its own, beside the pack in [`domains/data-science`](../data-science/README.md), so that only this image carries the ML stack (pandas, scikit-learn, torch, CatBoost, LightGBM, XGBoost, pytabkit and Optuna). The pack never imports it, and the engine and worker that load the pack never install it.

## Where it fits

ds-tools is a domain's **tool server**, built on [`governor-mcp-kit`](../../packages/governor-mcp-kit/). The engine's launcher (`launcher-docker`) starts one container per run from the `mr-governor/ds-tools` image, on a network of its own, and registers it with agentgateway on that run's endpoint as the target `ds-tools`. Nothing calls it directly:

- the **agent-worker** calls its agent tools through the gateway, which allows each phase's role only its own tools (compiled from the pack's `lifecycle.yaml`);
- the **engine** calls its engine-only tools through the gateway, under the pack's engine role, for preflight and between-phase actions.

The container can reach no other service and no internet. It reads its dataset from the datasets volume (read-only, at `/datasets`) and writes results and checkpoints to its own run's directories in the run store. See [decision record 0008](../../docs/decisions/0008-ds-tools-server.md) for the design, and the [compose README](../../infra/compose/README.md#networks) for the network rules.

## Using it

You do not run ds-tools by hand: the launcher starts it when a data-science run begins. What you control is the run's **launch options** (`--launch` on `mrg submit`), which reach the container as `MRG_LAUNCH_OPTIONS` and are validated by `LaunchOptions` in `settings.py`:

| Option | Default | What it is |
|---|---|---|
| `data_path` | (required) | A CSV file, or a directory of CSV files, under `/datasets`. |
| `train_file` | `train.csv` | In a directory, the primary training file, loaded as `dataset`. Other CSV files load as auxiliary datasets. |
| `ignore_files` | `sample_submission.csv` | File names in a directory that are not loaded. A list, or a comma-separated string. |
| `job_timeout` | the kit's default (four hours) | Seconds a job may run. |

A `README.md` or `README.txt` next to or inside the dataset is read (up to 32 KB) and given to the agent as labelled data: use it for a data dictionary or problem statement.

What to predict, and how to score it, are not launch options. They are run parameters (`--param target_col=...`) that the pack's preflight resolves and seeds into the server through the engine-only `seed_run_config` tool ([data-science README](../data-science/README.md#using-it)).

The launcher also sets `MRG_RUN_ID`, `MRG_TARGET` (`ds-tools`) and `MRG_RUN_STORE_ROOT` (the run store's mount), and the kit's TLS settings (`MRG_MCP_TLS_CERT_FILE`, `MRG_MCP_TLS_KEY_FILE`). The results directory is always the run's own `results/` tree, so a run cannot point it at another run's files.

### Inside the server

| Part | File | What it does |
|------|------|--------------|
| Tools | `tools/` | The agent tools by area: `eda`, `cleaning`, `feature_eng`, `classification` (the model fits for every goal), `forecasting`, `evaluation` and `archive`. Each takes the run's `Ledger` and a parameter model. |
| Parameters and descriptions | `schemas.py`, `descriptions.py` | Each tool's parameter model (a kit `ToolParams`) and the description listed to the model. When-to-call guidance belongs in the pack's prompts, not here. |
| Registry | `registry.py` | `TOOLS`: every tool's name, function, parameter model and mode. `CHILD` tools (the long fits and searches) run as jobs in the kit's killable child process; `THREAD` tools run as thread jobs; `READ` answers inline and may not write; `ENGINE` tools only the engine may call; `INLINE` is everything else. A tool that takes `progress_cb` reports progress. |
| Engine-only tools | `engine_tools.py` | `inspect_dataset`, `check_metric`, `get_capabilities`, `seed_run_config`, `get_config`, `get_ledger_value`, `set_modeling_iteration` and `persist_oofs`, which the pack's engine policy calls. They are marked engine-only, so no agent role may hold them. |
| Dispatcher | `dispatch.py` | Runs every tool, whatever its mode, and adds the structured content the pack's gates and policy read: `metrics` and the target metric, `shape` and `previous_shape`, `refusal_code` and dataset listings. A refusal is a normal result with a `refusal_code`, not an error. |
| Ledger and loading | `ledger.py`, `loading.py`, `csv_io.py`, `readme.py` | The run's datasets and state in the kit's ledger, loaded at start from the launch options, with the content fingerprint and schema hash the pack uses for memory scopes. |
| Server | `server.py`, `settings.py`, `__main__.py` | The composition root: reads the launcher's variables, opens the run store, loads the data and serves HTTPS (`python -m governor_ds_tools`). `listing_server` is registered under the `governor.tool_server` entry point as `ds-tools`, so `mrg catalog approve --image` can list the image's tools offline. |

### Building the image

Build and check it from the repository root (`make images` tags it `mr-governor/<directory>:dev`; the compose stack builds it as `mr-governor/ds-tools:${MRG_TAG}`):

```sh
make images PROJECTS=domains/ds-tools
scripts/check-image.sh mr-governor/ds-tools:dev
scripts/check-ds-tools-image.sh mr-governor/ds-tools:dev
```

`check-ds-tools-image.sh` starts the image the way the launcher does (its environment, a read-only dataset, the run store) and checks that it reports healthy, answers `/healthz` over HTTPS, writes nothing outside the run's directories, does not run as root and exits cleanly on SIGTERM.

The image runs as a non-root user, and its `HEALTHCHECK` is the kit's HTTPS probe. The ML dependencies install in their own layer, so a source change rebuilds quickly. The build runs one child-process round trip, so a broken child spawn fails the build rather than a run. On Linux, torch comes from the CPU-only wheel index.

## Extension points

**Add a tool.** A new tool has to be added in both projects, because the pack's catalog is what the gateway policy is compiled from:

1. Write the function in the right `tools/` module, taking the `Ledger` and its parameter model, and returning a `ToolResult`. Return a refusal (with a code) for bad input the agent can fix.
2. Add its parameter model to `schemas.py` and its description to `descriptions.py`.
3. Add a `DsTool` entry to `TOOLS` in `registry.py` with the right mode. Use `Mode.CHILD` for anything that may take more than a few seconds, so it can be cancelled.
4. In the data-science pack, add the name to `_AGENT_TOOL_NAMES` in `pack/tools.py`, to the right role or goal list in `pack/lifecycle.yaml`, and to the phase's prompt. Mark it in `RISKY_TOOLS` if it has side effects worth screening.
5. Run `make policy` to recompile the gateway policy, and commit the result.

`tests/contract/test_manifest.py` fails if what the server lists and the pack's catalog differ, including the engine-only marks.

**Optional capabilities.** The `forecasting` extra (`pmdarima`, `prophet`) is declared in `pyproject.toml` but not installed in the image yet (review queue, 1.2). `get_capabilities` reports whether it is present, and the pack's preflight halts a forecasting run that needs it.

## Tests

```sh
uv run pytest domains/ds-tools
```

- `tests/unit/`: the ported tool tests, each against a server over a small dataset (`tests/conftest.py`).
- `tests/contract/`: the kit's tool-server contract (`KitToolServerContract`), and the manifest and result fields pinned against the data-science pack.
- `tests/parity/`: GOVERNOR's scripted end-to-end scenarios, replayed on mr-governor ([decision record 0010](../../docs/decisions/0010-parity-suite.md)). Each runs the real engine, the data-science pack and a real ds-tools server behind the testkit's fake gateway, on both agent runtimes, with only the model scripted. With `make stack-up MRG_DOMAIN=data-science` and then `make stack-test MRG_DOMAIN=data-science`, the suite's compose layer runs through the real stack.

The parity scenarios are the regression oracle for the port: a change may alter how a scenario runs, but not what it asserts, without a decision record.

## Learn more

- [Decision record 0005](../../docs/decisions/0005-spike-s5-realmlp-linux.md): child jobs and the RealMLP spike
- [Decision record 0006](../../docs/decisions/0006-mcp-kit-visit-fence-and-jobs.md): the kit's visit fence and jobs
- [Decision record 0008](../../docs/decisions/0008-ds-tools-server.md): this server, and why pandas stays below 3 and torch below 2.15
- [Decision record 0010](../../docs/decisions/0010-parity-suite.md): the parity suite
