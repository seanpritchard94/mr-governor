# governor-mrg-cli

`mrg`, the command line for the engine's run API (plan 1.7). It replaces the `governor` command in GOVERNOR's `runner.py`: the run happens in the engine, and `mrg` submits it, follows its events and fetches its results over HTTPS.

```sh
export MRG_CA_FILE=infra/certs/out/ca.crt      # the compose stack's development CA
uv run mrg submit --launch '{"corpus": "harbour-town", "question": "Why did the town change its water source in 2019?", "key_points": [{"id": "kp1", "phrasings": ["fertiliser runoff"], "sources": ["council-minutes-2019-03"]}]}' --follow
uv run mrg submit --launch '{"data_path": "/datasets/sample-classification"}' \
    --param target_col=churned --no-resume --follow
uv run mrg status RUN_ID
uv run mrg events RUN_ID
uv run mrg cancel RUN_ID
uv run mrg results RUN_ID --output results/   # records/ and artifacts/ under results/RUN_ID/
```

| Option | Meaning |
|---|---|
| `--launch`, `--launch-file` | The run's launch options (a JSON object): the domain's tool server reads them, for example ds-tools' `data_path`. |
| `--param KEY=VALUE`, `--params` | Run parameters for the domain's preflight (`target_col`, `goal`, `metric`, ...). A value that parses as JSON is sent as JSON. |
| `--model TIER=MODEL` | Bind a model tier for this run. |
| `--no-resume` | Start fresh even when a matching checkpoint exists. A submit resumes by default, as GOVERNOR's `--resume` did. |
| `--restart-from PHASE` | Restart from that phase's boundary. |
| `--follow` | Print each event (`<kind> <json>`) until the run ends, then its summary. |

Settings: `MRG_ENGINE_URL` (default `https://localhost:8443`) and `MRG_CA_FILE`, overridden by `--engine` and `--ca-file`, and `MRG_OPERATOR_KEY_FILE`, the operator's key, which every command that calls the engine presents as its bearer token, because the engine's run API answers no one else (the compose stack's `infra/compose/operator/<MRG_STACK>/operator.key`, records 0028 and 0030). `catalog approve` needs it only with `--live`; `policy compile` and `decisions calibrate` call no engine. Exit codes: 0 when the command worked (and, for `--follow`, `status` and `results`, a run that has ended ended in success; `status` of a running run is 0), 1 when the run did not succeed, when the engine could not write one of its records (`records not written`, record 0031), or, for `results`, when the run is still running or auditing, 2 for a usage error, a CA file that cannot be loaded, or an engine that refused or could not be reached.

Results come from the engine's `GET /runs/{run_id}/files/{records|artifacts}`, read from the run store, so `mrg results RUN_ID --output DIR` still fetches a run an earlier engine process finished (without its summary, which only the process that ran it holds). Checkpoints are never served.

## Importing GOVERNOR's runs

`mrg memory import` (plan 4.6, decision record 0044) gives mr-governor GOVERNOR's history. Each argument is one finished run's `results/<run>/` directory, all on the same data; `--launch` names that data in the stack's datasets volume:

```sh
uv run mrg memory import ~/git/GOVERNOR/results/2026-04-19-13-07-46-Titanic-Dataset \
    --launch '{"data_path": "/datasets/titanic"}'
```

`mrg` sends each directory's `.json` and `.jsonl` files (it only reads them) to the engine's `POST /memory/imports`. The engine launches ds-tools on the data for the run's memory scope, and the domain's memory policy turns the files into facts, which go through the engine's outbox to memory-service (redacted and triaged there) under `governor-<run>`. Importing a run again stores nothing new. `--param KEY=VALUE` overrides the inspection's parameters, such as `dataset_id`. Exit code 1 when the inspection halted (for example `target_not_found`: the launch options name other data) or found no scope.

Tests: `tests/unit/` drives `mrg` against the engine's real run API in process; `tests/compose/` (marked `compose`, run by `make stack-test`) drives it against the compose stack.
