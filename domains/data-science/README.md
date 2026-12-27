# governor-data-science

The data-science domain (architecture 7.8, implementation plan 1.2 and 1.3).

- `governor_data_science.pack`: the domain pack. `lifecycle.yaml` in the core
  schema, with GOVERNOR's `GoalConfig` in its `domain_config`; the phase
  prompts; the DS gates (runaway-FE column cap, scorecard); the engine policy
  (preflight, context providers, between-phase actions, the resample rule,
  finalize); the progress signal; and the outcome and report builder. It is
  loaded through the `governor.domain` entry point `data-science`.
- ds-tools, the MCP server, arrives in 1.2 as a sibling module. The pack reads
  its results only through the structured fields documented in
  `governor_data_science.pack.results`, and names its tools in
  `governor_data_science.pack.tools`, whose catalog is a stand-in for the
  ds-tools manifest until 1.2.
