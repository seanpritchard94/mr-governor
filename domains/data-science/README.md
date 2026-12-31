# governor-data-science

The data-science domain pack: it runs a tabular machine-learning project from exploratory analysis to evaluation, as six phases. It is a port of GOVERNOR's data-science workflow, the system mr-governor replaces, and shows what a large domain looks like: goals with their own tool lists and prompts, a scorecard, and an engine policy that acts between phases.

The pack imports no ML library. Its 70-odd tools live in a separate project, [`domains/ds-tools`](../ds-tools/README.md), so that only the tool server's image carries the ML stack.

## Where it fits

This is a **domain pack** (see "Words you will meet" in the [top-level README](../../README.md#words-you-will-meet)). It implements the `DomainPack` port (`governor_core.ports.domain`) and registers itself under the `governor.domain` entry point as `data-science`. The engine loads it to run the lifecycle and its engine policy; the agent-worker loads it for its gates. The tools it names are served by `ds-tools`, one container per run, which the engine launches and the agent reaches only through agentgateway.

```mermaid
flowchart LR
  EDA -->|success| C[Cleaning]
  C -->|success| FE[FeatureEngineering]
  C -->|data_issue| EDA
  C -->|another_pass| C
  FE -->|success| M[Modeling]
  FE -->|data_issue| C
  M -->|success| T[Tuning]
  M -->|"data_issue, below_threshold"| FE
  T -->|success| EV[Evaluation]
  T -->|data_issue| M
  T -->|below_threshold| FE
  EV -->|success| E((end))
  EV -->|below_threshold| FE
```

The pack never imports ds-tools. It reads ds-tools' results only through the structured fields documented in `pack/results.py`, and names the tools in `pack/tools.py`. ds-tools' contract tests pin its served manifest and result fields against those two files ([decision record 0008](../../docs/decisions/0008-ds-tools-server.md)).

For how a pack fits the engine, see the [codebase tour](../../docs/guides/codebase-tour.md#domains-the-work-itself). The smaller [`example`](../example/README.md) pack is the reference to read first.

## Using it

Bring the stack up for this domain and submit a run on a CSV dataset. `make live-up` uses a real model, so it needs `ANTHROPIC_API_KEY` in your shell and spends money; `mrg` needs `MRG_CA_FILE` and `MRG_OPERATOR_KEY_FILE` exported, as in [Getting started](../../docs/guides/getting-started.md#3-run-the-research-agent-on-a-real-model):

```sh
make live-up MRG_DOMAIN=data-science
uv run mrg submit --follow --launch '{"data_path": "/datasets/titanic"}' --param target_col=Survived
```

A run has two kinds of input:

- **Launch options** (`--launch`) tell the ds-tools container where its data is. They are ds-tools' `LaunchOptions`: `data_path` (a CSV file, or a directory of CSV files, under `/datasets`), `train_file`, `ignore_files` and `job_timeout`. See the [ds-tools README](../ds-tools/README.md#using-it).
- **Run parameters** (`--param key=value`) say what to do. They are `DsRunParameters` in `pack/config.py`:

  | Parameter | Default | What it is |
  |---|---|---|
  | `target_col` | (required) | The column to predict. |
  | `goal` | `auto` | `classification`, `regression` or `forecasting`. `auto` infers classification or regression from the target column. |
  | `metric` | the goal's `default_metric` | The target metric. Preflight halts if ds-tools cannot compute it. |
  | `target_score` | the goal's `default_target_score` | The score that counts as good enough. Only classification sets a default (0.80). |
  | `group_col` | none | A grouping column, for grouped cross-validation. |
  | `dataset_id` | the dataset's schema hash | Overrides the memory scope, to carry history across a schema change. |

Preflight checks all of this before any model is called: it inspects the dataset through ds-tools' engine-only `inspect_dataset` (the engine never reads the data itself), halts if the target column is missing, infers the goal, checks that ds-tools has any capability the goal needs (forecasting's extra), resolves the metric and target, and seeds the run's configuration with `seed_run_config`. The seeded configuration is `RunConfig` in `pack/runconfig.py`.

### The parts of the pack

All files are under `src/governor_data_science/`.

| Part | File | What it does |
|---|---|---|
| Lifecycle | `pack/lifecycle.yaml` | Six phases, one agent role per phase plus `ds.engine`, one model tier (`standard`), per-phase tool-call budgets, `max_backtracks: 3`, and `budget_exhausted_triggers: [data_issue, below_threshold]`. Its `domain_config` declares the **goals**: `classification`, `regression` and `forecasting`, each with a default metric, report metrics and the tool lists that the Modeling, Tuning and Evaluation roles name as `$goal.modeling_tools`, `$goal.tuning_tools` and `$goal.evaluation_tools`. |
| Domain settings | `pack/config.py` | `DsDomainConfig` and `GoalConfig` (the `domain_config` block), and `DsRunParameters` (a run's parameters). A goal may override a phase's prompt (`prompts`) and require a ds-tools capability (`requires_capability`). |
| Prompts | `pack/prompts/*.txt` | One per phase, plus forecasting's overrides for FeatureEngineering, Modeling, Tuning and Evaluation. |
| Tool names | `pack/tools.py` | `DS_TOOLS_CATALOG`, the ds-tools tool listing the gateway policy compiles from, with the engine-only tools (`ENGINE_ONLY_TOOLS`) and the risky ones (`RISKY_TOOLS`: `create_formula_column` and `generate_submission`). |
| Result fields | `pack/results.py` | The structured content the gates and policy read from ds-tools results: scores (`metrics`, `target_metric`, `target_score`, `historic_best`), shape changes (`shape`, `previous_shape`, `primary`) and refusal codes. Every model ignores unknown fields, so a tool may add fields freely. |
| Gates | `pack/gates.py`, `pack/scorecard.py` | `RunawayFeGate`: a FeatureEngineering visit that grows the primary dataset by too many columns exits with `success`, so Modeling can report feature importance. `ScorecardGate`: every few metric-bearing results it injects a reflection, and in Modeling and Tuning it forces `below_threshold` after enough stagnant reflections. |
| Engine policy | `pack/policy.py`, `pack/preflight.py`, `pack/context.py`, `pack/directives.py` | `DataScienceEnginePolicy`. Preflight (above). At phase start, context sections (the dataset's README as labelled data, the data-size regime, the run configuration) and between-phase actions. At phase end, the early-backtrack directive, the wide-dataset override after Cleaning, the forward redirect when a visit is past its peak, the Modeling-exit archive and the resample rule. `finalize` blends as a last chance when the backtrack cap stopped the run, refreshes the final metrics and builds the outcome. A failed between-phase call is logged and skipped. |
| Progress signal | `pack/progress.py`, `pack/metrics.py` | `DsProgressSignal`: the best target-metric score a visit's results report, with its direction from the metric (lower is better for errors). The core's stagnation and plateau halts read it. |
| Outcome | `pack/outcome.py` | `DsOutcome`, the run's `domain_outcome`, and the report builder (best model, suspected leak, summary). |
| Memory policy | `pack/memory.py` | `DsMemoryPolicy`. The scope is the primary dataset's schema hash (`schema.<hash>`), or `id.<dataset_id>` when given. After each visit it keeps short facts built from typed results with no model call (`ds.data_change`, `ds.model_result`, `ds.pitfall`, `ds.backtrack`), and after the run `ds.run_outcome` and `ds.best_recipe`. |
| History import | `pack/backfill.py` | `read_governor_run`: turns a finished GOVERNOR run's `summary.json` and `audit.jsonl` into the same memory facts, for `mrg memory import`. The memory policy exposes it as `read_history`. |
| Decision-model questions | `pack/questions.yaml` | Two score questions, `data-science.transition-justified` and `data-science.directive-applied`, ported from GOVERNOR's judges of the same names. |
| Output guard | `pack/__init__.py` (`OUTPUT_GUARD`) | G6 screens every string of the outcome and text artifacts (`*.md`, `*.txt`, `*.json`, `*.html`), not data files such as submissions. |
| The pack | `pack/__init__.py` | `DataSciencePack` and `load`, the entry point. Its `EngineProfile` launches and checkpoints `ds-tools`, lists the `_config_*` ledger keys a restore leaves alone (`RESTORE_SKIP_KEYS`, so the new run's configuration wins), and holds per-goal prompt overrides and a purpose and exit criteria per phase (`PHASE_BRIEFS`). |
| Outcome telemetry | `telemetry.py` | `DsOutcomeTelemetry`: the outcome fields the Phoenix evaluators read, as `governor.*` run-span attributes. |
| Evaluations | `evals/phoenix/` (project root) | The Phoenix code evaluators and LLM judges that score this pack's runs, ported from GOVERNOR. See [its README](evals/phoenix/README.md). |

## Extension points

- **Run your own tabular data without writing code.** Put the CSV files in `infra/compose/datasets/<name>/` and submit with `--launch '{"data_path": "/datasets/<name>"}' --param target_col=<column>` ([Getting started, Part 2](../../docs/guides/getting-started.md#first-decide-whether-you-need-a-new-domain)).
- **Add or change a goal.** Add an entry under `domain_config.goals` in `pack/lifecycle.yaml` with its `default_metric`, `modeling_tools` and `evaluation_tools` (and optionally `tuning_tools`, `report_metrics`, `default_target_score`, `prompts` and `requires_capability`). The roles pick up its lists through `$goal.*`. Run `make policy` afterwards, because the compiled gateway policy depends on the lifecycle.
- **Add a tool.** Add it to ds-tools (see [its README](../ds-tools/README.md#extension-points)), name it in `_AGENT_TOOL_NAMES` in `pack/tools.py`, add it to the right role or goal list in `pack/lifecycle.yaml`, mention when to call it in the phase's prompt, and run `make policy`. ds-tools' `tests/contract/test_manifest.py` fails if the served tools and this catalog differ.
- **Change a prompt.** Edit `pack/prompts/<phase>.txt`, or give a goal its own file through the goal's `prompts` map.
- **Build a different domain.** Start from the [`example`](../example/README.md) pack instead: it is smaller and is the reference for the `DomainPack` protocol. Borrow from this pack where you need goals (`goal_tool_lists`), per-goal prompts (`EngineProfile.goal_prompts`), stateful gates or a history importer.

## Tests

```sh
uv run pytest domains/data-science
```

- `tests/unit/`: the lifecycle, gates, scorecard, engine policy, resample rule, memory policy, history import and outcome.
- `tests/contract/`: the testkit's `DomainPackContract` and `OutcomeTelemetryContract`, a checkpoint restore with the pack's skip list, and every Phoenix eval definition checked against the spans the Phoenix adapter really exports. The adapter, the MCP kit and the file-system run store are dev dependencies only: pack code never imports them.

The whole lifecycle runs against the real ds-tools server in ds-tools' parity suite (`domains/ds-tools/tests/parity`), in process and, with `make stack-test MRG_DOMAIN=data-science`, through the compose stack.

## Learn more

- [Decision record 0008](../../docs/decisions/0008-ds-tools-server.md): the ds-tools server and the pack's boundary with it
- [Decision record 0010](../../docs/decisions/0010-parity-suite.md): the parity suite
- [Decision record 0041](../../docs/decisions/0041-domain-memory-policy.md): the domain memory policy
- The [implementation plan](../../docs/design/implementation-plan.md), subphases 1.2, 1.3 and 1.6, for how the port from GOVERNOR was split
