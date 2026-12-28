# 0010: The parity suite

As of 2026-12-27. Subphase 1.8.

## Context

GOVERNOR's `tests/e2e` drove its engine and MCP server with the LLM swapped for a `ScriptedOrchestrator` that replayed canned tool calls per phase visit, over 12 scenarios (11 in `test_scripted.py`, the restart in `test_resume.py`). The implementation plan makes them mr-governor's regression oracle (section 2): a change may alter how a scenario runs, not what it asserts, unless a decision record says why. This record is that, for the port. Plan 1.8 also asks for four new scenarios, and the review queue left three items for this subphase (1.2 item 3, 1.4 item 11, 1.9 item 13).

## Decision

1. **`ScriptedRuntime` in the testkit** (`governor_testkit.scripted_runtime`). An `AgentRuntime` that takes the next script for the visit's phase and runs it on a real runtime built around a `ScriptedModelClient` (the reference runtime, in the suite). Only the model is scripted: the calls go through the visit's `ToolSession` with its token, the worker's gates are asked, directives and budgets are enforced and every call is reported. A phase entered with no script left fails the run, as GOVERNOR's harness did. `VisitScripts` keeps a log of each visit's requests and outcome (GOVERNOR's `received_inbound`).

2. **Where it lives.** The suite is `domains/ds-tools/tests/parity/`, one test module plus `scenarios/*.yaml` and `datasets/` (copied from GOVERNOR's `tests/e2e/fixtures`, without its generator). It cannot be in `packages/` (the plan's exit check finds no data-science text there), and ds-tools already depends on the pack for its contract tests. Scenarios are YAML data, not modules, because pytest's importlib mode forbids test modules importing each other, and so the compose layer can load the same files.

3. **The real path.** Each scenario runs the engine service's `RunManager` over `WorkflowEngine` with the audit recorder, the data-science pack, a real ds-tools server built by the kit and mounted per run on the testkit's `FakeGateway` (which enforces the roles the engine compiled), and the real `runstore-fs` on a temporary directory. Visits run in process (`InProcessDispatcher`) for every scenario, and three scenarios also run over HTTP: the engine's `HttpPhaseDispatcher` drives the real agent-worker app under uvicorn, and every session speaks MCP streamable HTTP to the agentgateway-shaped `HttpGateway`. This settles review queue 1.4 item 11.

4. **Calls outside the phase's role are refused, not run.** GOVERNOR's harness called `server.call_tool` directly, which had no phase check, so some scripts call tools their phase does not hold: `calc_metrics` in classification and regression Tuning, `calc_forecast_metrics` in forecasting Modeling and Tuning, `get_stats` in Modeling. The scenarios mark these `denied: true`, the gateway refuses them, and the suite checks each refusal came from the gateway. The scripted model is strict about tools in every other visit.

5. **Changes to how scenarios run** (not to what they assert):
   - `happy_forecasting`: the two `calc_forecast_metrics` calls outside Evaluation are dropped. Refused, they leave the target metric uncomputed after an evaluation call, which trips the early-backtrack guard; in GOVERNOR they ran. The forecasting extra is not installed, so the scenario's ds-tools reports the capability (no scripted call needs it).
   - `target_metric_na_early_backtrack`: the re-entered FeatureEngineering visits call `resample` as well as `get_stats`, because the runtime enforces the guard's directive (`required_tools: {get_stats, resample}`) and GOVERNOR's harness did not.
   - `directive_carry`: the re-entered visit calls the directive's required tool before succeeding, for the same reason.
   - `open_finding_discharge`: `feature_importance` takes `top_n`; GOVERNOR's script passed `top_k`, which its schema silently ignored.
   - `global_stagnation`: the last Modeling visit's `get_stats` is refused (item 4); it still scores nothing, which is all the scenario needs.
   - Prompts differ in bytes from GOVERNOR's (dashes replaced, review queue 1.3 item 9). A scripted model does not read them, so parity here is behaviour, not prompt text.

6. **Assertion mapping.**
   - `summary_files_present` checks the engine's run records, `summary.json` and `audit.jsonl`. GOVERNOR's `ledger_summary.txt` was written by its harness, not its engine, so it is dropped.
   - `audit.jsonl` must hold well-formed events with a `kind` (GOVERNOR's `event`), one `run_finished`, and tool and phase events when the run ran a phase.
   - GOVERNOR's `origin=engine_early_backtrack_guard` on a synthetic directive becomes the visit record's `transition_overridden` with the policy's trigger and directive (`overrides`).
   - Inbound directives are read from each visit's `PhaseSpec.directive`, and open findings from the `open_finding` sections of its system prompt.
   - Restart: GOVERNOR's `checkpoints/<fingerprint>/` becomes the first run's `checkpoints/<run>/` tree and its engine-only index (record 0007). `phases_visited` lists what the restarted run itself visited (Modeling, Tuning, Evaluation), the 1.4 engine's rule; GOVERNOR listed the kept phases too. The full pipeline is the run's `committed`, which the test checks.

7. **New scenarios** (plan 1.8): `group_column` (preflight seeds `region_id`, the holdout split keeps regions whole, the outcome reports the column); `resample_undo_before_tuning`; `resample_refusal_budget` (a one-shot fault on `restore_unresampled_split`, which the policy logs and steps over, lets `stack_models` meet a resampled split; the visit then spends its 60 tool calls, exits `data_issue`, and the directive forbids `resample`); `last_chance_blend` (four `data_issue` backtracks halt as `loop_guard`; finalize undoes the resample and blends the iteration archive after the last visit). A forecasting run without the extra halts at preflight (`missing_capability`).

8. **Strict arguments.** Every scripted call not marked `denied` or `error` must succeed. With ds-tools refusing unknown arguments (`extra="forbid"`), the only scenario that relied on an ignored argument was `open_finding_discharge` (item 5). This settles review queue 1.2 item 3.

9. **The compose layer.** `test_scenario_through_compose` runs eight scenarios through the compose stack (1.7): `mrg` submits to the engine over HTTPS, the engine launches a ds-tools container per run behind agentgateway, the agent-worker runs each visit, and the mock provider answers from the scenario's turns (`Visit.mock_turns`, the same calls the in-process script makes). It checks what the run's own records show (`summary.json` and `audit.jsonl`, through `assert_run`) and that the mock's script was used up. It runs under `make stack-test MRG_DOMAIN=data-science`, so CI's compose job runs it on merge, nightly and on pull requests labelled `compose`. The stack's init service copies the suite's `datasets/` to `/datasets/parity` in the datasets volume. The scenarios left out are those with a call the gateway must refuse (in Phase 1 the gateway lets the agent call every tool, review queue 1.7 item 8, so the call would run), an injected fault or reported capability (the tool server is a container), or two runs (the restart); the in-process layer covers them.

## Consequences

- The in-process suite runs on every pull request through `make test`; it takes about four minutes, mostly in real fits.
- The compose layer checks results and records only: the visit-by-visit checks (directives and findings each visit was sent, the gateway's refusals) need the in-process layer's script log.
- What the suite does not prove: the gateway's enforcement (Phase 2) and a live model.
- Testkit changes: `GatewayLauncher` accepts an async server factory and a `base_url` (so it can name an `HttpGateway`'s endpoint), and `serve_asgi` serves any ASGI app on an ephemeral port.
