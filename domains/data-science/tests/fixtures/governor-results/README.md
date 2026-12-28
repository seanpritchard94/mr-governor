# GOVERNOR results fixtures (plan 4.6)

Three finished GOVERNOR runs, copied from GOVERNOR's `results/` directory for the backfill tests (`pack.backfill`, `mrg memory import`):

- `2026-04-19-13-07-46-Titanic-Dataset`: an early summary (metrics only, no termination reason), every phase forward. Its data is `infra/compose/datasets/titanic`, so the compose test imports it and primes a new run with it.
- `2026-04-20-14-28-02-heart-disease-all`: two backtracks (`below_threshold`) and a stale best model.
- `2026-06-12-19-27-14-playground-series-s6e5-a`: a late summary with the best model and its recipe.

`summary.json` is verbatim. `audit.jsonl` keeps every event but the `tool_call` ones, which hold tool results (rows of data) that the import does not read. They were checked for personal data before they were copied: they hold column names, scores and the agent's reasoning about the data, and no names, paths or contact details.
