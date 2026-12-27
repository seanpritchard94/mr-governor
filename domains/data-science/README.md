# governor-data-science

The data-science domain pack (architecture 7.8, plan 1.2 and 1.3). Built so far:

- `evals/phoenix/`: the Phoenix eval definitions (code evaluators and LLM judges) that score this pack's runs, ported from GOVERNOR's `evals/phoenix/` (plan 1.6). See its README.
- `governor_data_science.telemetry`: the run-span attributes those evaluators read, mapped from the pack's `domain_outcome` (the span contract in `governor_core.telemetry`).

Unit tests go in `tests/unit/`; `tests/contract/` runs the testkit's contract suites and checks every eval definition against the spans the Phoenix adapter exports.
