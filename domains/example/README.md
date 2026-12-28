# governor-example

The minimal `example` domain pack (plan 1.10, architecture 7.8): the core's fitness function. If the core must change to support it, the core has a domain leak. It is also the reference `DomainPack` for the testkit's contract suite. Later phases add each new domain extension point here as well as to data science: the memory policy (4.2), domain questions (5.3), the output guard (6.5) and risky-tool marking (6.7).

The workflow: collect notes on a topic's facts, then write a draft that states them.

```mermaid
flowchart LR
  C["Collect<br/>(example.collect)"] -->|success| W["Write<br/>(example.write)"]
  W -->|success| E((end))
  W -->|below_threshold| C
```

| Part | Where | What it does |
|------|-------|--------------|
| Lifecycle | `lifecycle.yaml` | Two phases, three roles (two agent roles and the engine role), budgets, `domain_config.target_score` (validated by `ExampleConfig`). |
| MCP server `notes` | `tools.py` | Built on the MCP kit, one instance per run. Agent tools: `list_facts`, `list_notes` (read-only), `add_note`, `write_draft` (refuses with `no_notes`), `score_draft` (structured `score`). Engine-only: `inspect` (fingerprint), `seed` (`_config_target_score`), `report`. The kit adds job status, the ledger summary, the visit fence and checkpoints. |
| Prompts | `prompts/*.txt` | One per phase, named by the phase's `prompt`. |
| Gate | `gates.py` | `NoNotesGate`: a `no_notes` refusal from `write_draft` ends the Write visit with `below_threshold` and a directive that requires `add_note`. Reads the structured refusal code. |
| Progress signal | `progress.py` | `DraftScoreSignal`: the visit's best `score_draft` score, higher is better; a `below_threshold` exit without a better score is a barren trip. |
| Engine policy | `policy.py` | `preflight` halts with `no_facts` or seeds the target score and returns the fingerprint; `on_phase_start` adds the target (instruction) and the topic (quoted tool output); `on_phase_end` turns a `success` under the target into `below_threshold`; `finalize` builds `domain_outcome`. |
| Questions | `questions.yaml` | One decision-model question, `example.draft-states-the-notes` (a predicate), the reference for a pack's own catalog (plan 5.3). The pack serves it as `questions()`. |
| Outcome telemetry | `telemetry.py` | `ExampleOutcomeTelemetry`: the outcome's score, target and notes as `governor.example.*` run-span attributes. |
| Pack | `pack.py` | `ExamplePack` and the entry point `governor.domain` = `example`. The engine profile launches `notes`, checkpoints it and skips `_config_target_score` on restore. |
| Container | `Dockerfile`, `server.py` | `python -m governor_example.server`: HTTPS on `MRG_MCP_PORT` (8443), the kit's health probe, the launcher's `MRG_RUN_ID`, `MRG_TARGET`, `MRG_LAUNCH_OPTIONS` (`topic` and `facts`) and `MRG_RUN_STORE_ROOT` (checkpoints through `runstore-fs`), as ds-tools reads them. |

Launch options (`RunRequest.launch_options`): `{"topic": "...", "facts": ["...", ...]}`.

Tests: `tests/contract/` runs the `DomainPackContract` and the `OutcomeTelemetryContract`; `tests/unit/test_run.py` runs whole runs in process (the workflow engine, the reference runtime with a scripted model and the pack's gate, and the real `notes` server behind the testkit's fake gateway). The compose run (plan 1.7) is still to come.
