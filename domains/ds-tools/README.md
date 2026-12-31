# governor-ds-tools

The data-science domain's MCP tool server (plan 1.2, [decision record 0008](../../docs/decisions/0008-ds-tools-server.md)): GOVERNOR's data-science tools, ported onto the MCP kit as native MCP tools and served over HTTPS, one container per run. It is a project of its own, beside the pack in [`domains/data-science`](../data-science/README.md), so that only this image carries the ML stack (pandas, scikit-learn, torch, CatBoost, LightGBM, XGBoost, pytabkit, Optuna). The pack never imports it.

| Part | Where | What it does |
|------|-------|--------------|
| Tools | `tools/` | The agent tools by area: `eda`, `cleaning`, `feature_eng`, `classification` and the other model families, `forecasting`, `evaluation`, `archive`. |
| Registry | `registry.py` | How each tool runs: inline, as a thread job, or (the long fits and searches) as a child job in the kit's killable process. |
| Engine-only tools | `engine_tools.py` | `inspect_dataset`, `check_metric`, `get_capabilities`, `seed_run_config`, `get_config`, `get_ledger_value`, `set_modeling_iteration`, `persist_oofs`: what the pack's engine policy calls. No agent role holds them. |
| Dispatcher | `dispatch.py` | Runs every tool and adds the structured content the pack's gates and policy read (metrics, shapes, `refusal_code`). A refusal is a normal result with a `refusal_code`, not an error. |
| Ledger and loading | `ledger.py`, `loading.py`, `csv_io.py` | The run's datasets and state in the kit's ledger, loaded from the launch options. |
| Server | `server.py`, `settings.py` | The composition root: reads the launcher's `MRG_RUN_ID`, `MRG_TARGET`, `MRG_LAUNCH_OPTIONS` and `MRG_RUN_STORE_ROOT`, opens the run store, loads the data and serves HTTPS (`python -m governor_ds_tools`). |

Launch options (`RunRequest.launch_options`, `LaunchOptions` in `settings.py`): `data_path`, a CSV file or a directory of CSV files under `/datasets`; `train_file` (default `train.csv`) in a directory; `ignore_files` (default `sample_submission.csv`); and `job_timeout` in seconds.

Tests: `tests/unit/` holds the ported tool tests, run against the testkit's ledger; `tests/contract/` runs the tool-server contract; `tests/parity/` replays GOVERNOR's scenarios (plan 1.8, [decision record 0010](../../docs/decisions/0010-parity-suite.md)), in process and, with `make stack-test`, through the compose stack.

Build and check the image from the repository root (`make images` tags it `mr-governor/<directory>:dev`):

```sh
make images PROJECTS=domains/ds-tools
scripts/check-image.sh "mr-governor/$(basename domains/ds-tools):dev"
scripts/check-ds-tools-image.sh "mr-governor/ds-tools:dev"
```

The image runs as a non-root user, and its `HEALTHCHECK` is the kit's HTTPS probe.
