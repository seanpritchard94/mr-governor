# governor-data-science

The data-science domain (architecture 7.8, implementation plan 1.2, 1.3 and 1.6).

- `governor_data_science.pack`: the domain pack. `lifecycle.yaml` in the core
  schema, with GOVERNOR's `GoalConfig` in its `domain_config`; the phase
  prompts; the DS gates (runaway-FE column cap, scorecard); the engine policy
  (preflight, context providers, between-phase actions, the resample rule,
  finalize); the engine profile and progress signal; and the outcome and
  report builder; and its decision-model questions (`questions.yaml`, plan
  5.3: `data-science.transition-justified` and
  `data-science.directive-applied`, score questions from GOVERNOR's judges of
  the same names), served as `questions()`. It is loaded through the `governor.domain` entry point
  `data-science`.
- `governor_data_science.telemetry`: the run-span attributes the Phoenix
  evaluators read, mapped from the pack's `domain_outcome` (the span contract
  in `governor_core.telemetry`). The pack serves it as `outcome_telemetry()`.
- `evals/phoenix/`: the Phoenix eval definitions (code evaluators and LLM
  judges) that score this pack's runs, ported from GOVERNOR's `evals/phoenix/`
  (plan 1.6). See its README.
- ds-tools, the MCP server, is its own project
  ([`domains/ds-tools`](../ds-tools/README.md)), so the pack needs no ML
  stack. The pack reads its results only through the structured fields
  documented in `governor_data_science.pack.results`, and names its tools in
  `governor_data_science.pack.tools`; ds-tools' tests pin its served manifest
  and result fields against them (decision record 0008).

Unit tests go in `tests/unit/`; `tests/contract/` runs the testkit's contract
suites and checks every eval definition against the spans the Phoenix adapter
exports (the adapter is a dev dependency only; pack code never imports it).
