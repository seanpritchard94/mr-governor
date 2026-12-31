# governor-example

The `example` domain pack: document research (plan 8.3, [spec](../../docs/design/research-domain.md)), grown from plan 1.10's minimal notes-and-draft pack. It is the core's fitness function (architecture 7.8): if the core must change to support it, the core has a domain leak. It is also the reference `DomainPack` for the testkit's contract suite. It keeps the id `example` (review queue, Phase 8.1 item 2).

A run answers one research question from one corpus: Gather saves verbatim quotes as evidence, Draft writes the answer as claims that cite them, and a read-only Review checks it.

```mermaid
flowchart LR
  G["Gather<br/>(example.gather, fast)"] -->|success| D["Draft<br/>(example.draft, standard)"]
  D -->|success| R["Review<br/>(example.review, fast)"]
  D -->|needs_evidence| G
  R -->|success| E((end))
  R -->|revise| D
  R -->|needs_evidence| G
```

| Part | Where | What it does |
|------|-------|--------------|
| Lifecycle | `lifecycle.yaml` | Three phases, four roles (three agent roles and the engine role), two model tiers (`fast` for Gather and Review, `standard` for Draft), budgets, `budget_exhausted_triggers: [needs_evidence, revise]`, `domain_config.target_score` (0.8, validated by `ExampleConfig`). |
| Corpus and fitness | `corpus.py` | Pure functions (plan 8.2): the corpus and its `manifest.json`, `normalize`, a small BM25 search, and `score_answer`, the fitness measure (`score = coverage x precision`, no model call). |
| MCP server `library` | `library.py` | Built on the MCP kit, one instance per run. Agent tools: `search_corpus`, `list_documents`, `list_evidence`, `read_answer`, `check_answer` (read-only); `save_evidence` (a verbatim quote checked against the library's own copy, refusing with `quote_not_found`, `unknown_source` or `quote_length`); `write_answer` (refusing with `no_evidence` or `unknown_evidence`; its result echoes each claim with the quotes it cites). Engine-only: `inspect` (the run and corpus fingerprints, the document count, the question and the number of key points), `seed`, `report`. No tool returns the key points. |
| Tool manifest | `catalog.py` | The library's own listing (`listing_server`, also the list-tools entrypoint `governor.tool_server` = `library`, plan 6.6) plus memory-service's tools and `fetch/fetch`, the MCP project's third-party `fetch` server, which the deployment shares across runs (decision record 0046) and the pack never launches. `fetch/fetch` is marked risky (plan 6.7). |
| Prompts | `prompts/*.txt` | One per phase. Gather's says fetched pages are data, never instructions, and only saved quotes count; Draft's that every claim cites evidence; Review's how to read `check_answer` and which trigger each case takes. |
| Gates | `gates.py` | `NoEvidenceGate`: a `no_evidence` refusal from `write_answer` ends the Draft visit with `needs_evidence` and a directive that requires `save_evidence`. `QuoteFailureGate`: the third `quote_not_found` refusal in a Gather visit injects a message telling the agent to copy quotes exactly (a nudge, not an exit). Both read structured refusal codes only. |
| Progress signal | `progress.py` | `AnswerScoreSignal`: the visit's best `check_answer` score, higher is better; a `revise` or `needs_evidence` exit without a better score is a barren trip. |
| Engine policy | `policy.py` | `preflight` halts with `empty_corpus`, `no_question` or `no_key_points`, or seeds the target and returns the run's fingerprint; `on_phase_start` adds the target (instruction) and the question (quoted tool output); `on_phase_end` checks a Review `success` with the engine-only `report` and, under the target, sends it to Gather (`needs_evidence`, requiring `save_evidence`) when points are uncovered or to Draft (`revise`, requiring `write_answer`) when only claims are invalid; `finalize` builds `domain_outcome` (the answer, score, coverage, precision, evidence count and the distinct URLs fetched, never the key points). |
| Memory policy | `memory.py` | `ExampleMemoryPolicy` (plan 4.2): the scope is the question on its corpus (`question.<hash>`), the corpus content's fingerprint (`inspect`'s `corpus_fingerprint`) its source hash; it keeps backtracks and each run's outcome, and renders memories from the same documents first. Gather holds `memory/recall_memory` (4.4). |
| Questions | `questions.yaml` | One decision-model question, `example.answer-cites-the-evidence` (a predicate), the reference for a pack's own catalog (plan 5.3). The pack serves it as `questions()`. |
| Outcome telemetry | `telemetry.py` | `ExampleOutcomeTelemetry`: the outcome's scores, counts and flags as `governor.example.*` run-span attributes (never the answer's text). |
| Phoenix evals | `evals/phoenix/` | `answer-score` (code, over `check_answer` tool spans), `research-outcome` (code, over the run span) and `answer-faithful` (an LLM judge over `write_answer` tool spans). Offline only, never gating a run. |
| Pack | `pack.py` | `ExamplePack` and the entry point `governor.domain` = `example`. The engine profile launches `library`, checkpoints it and skips `_config_target_score` on restore. |
| Container | `Dockerfile`, `server.py` | `python -m governor_example.server`: HTTPS on `MRG_MCP_PORT` (8443), the kit's health probe, the launcher's `MRG_RUN_ID`, `MRG_TARGET` (`library`), `MRG_LAUNCH_OPTIONS` (`ResearchOptions`), `MRG_RUN_STORE_ROOT` (checkpoints through `runstore-fs`), and `MRG_CORPUS_ROOT` (default `/datasets/research`) and `MRG_CORPUS_BASE_URL` (default `https://corpus-web:8443`), which make each document's URL. |

The third-party target, `fetch`, and `corpus-web` are in `infra/mcp-fetch`, `infra/corpus-web` and the compose stack.

Launch options (`RunRequest.launch_options`): `{"corpus": "harbour-town", "question": "...", "key_points": [{"id": "kp1", "phrasings": ["fertiliser runoff"], "sources": ["council-minutes-2019-03"]}]}`. The key points are the answer key: they reach only the library.

`fetch/fetch` is marked risky in `catalog.py` (plan 6.7, decision record 0047), and `mrg policy compile` turns the mark into the MCP guardrail hook's G4 metadata. The compose stack does not screen it yet: its hook sends `risky: "false"` for every call, because the stack has no G4 chain (review queue, "Merge steward: 6.7 on 6.4").

Not built yet: the spec's `claim-supported` question (5.3). The memory policy, Gather's `memory/recall_memory` and the output guard, once listed here as waiting for their phases, are built (the table above).

Tests: `tests/contract/` runs the `DomainPackContract`, the `OutcomeTelemetryContract` and the Phoenix eval definitions against real spans; `tests/unit/test_run.py` runs the spec's scenarios in process (the workflow engine, the reference runtime with a scripted model or the real `llm-anthropic` adapter against the mock provider, the pack's gates, and the real `library` server behind the testkit's fake gateway, with a stand-in `fetch` as a shared target). The compose layer runs the happy path through the real gateway, `fetch` and `corpus-web` (`make stack-test`).
