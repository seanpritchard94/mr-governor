# governor-example

The document-research domain, and the reference domain pack. A run answers one question from one small document collection (a **corpus**): the agent gathers verbatim quotes as evidence, drafts an answer whose every claim cites that evidence, and then reviews it. Read this pack first when you build your own domain: it uses every part a pack can have, each in its simplest useful form.

It keeps the id `example` for historical reasons: it grew from the project's first minimal pack (review queue, Phase 8.1 item 2).

## Where it fits

This is a **domain pack** (see "Words you will meet" in the [top-level README](../../README.md#words-you-will-meet)): everything specific to one kind of work, in one project, so that the core stays domain-free. It implements the `DomainPack` port (`governor_core.ports.domain`) and registers itself under the `governor.domain` entry point as `example`.

The pack is loaded in two containers, and its tool server runs in a third:

- The **engine** loads the pack to run the lifecycle, build each phase's prompt, call the engine policy (preflight, phase start and end, finalize), track progress, prime phases from memory and launch the tool server.
- The **agent-worker** loads the pack for its gates, a fresh set for each phase visit.
- The **`library` tool server** (`server.py`, built from this project's `Dockerfile`) runs in its own container, one per run, started by the engine's launcher. The agent and the engine reach it only through agentgateway.

The research domain also uses two pieces of infrastructure it does not own: the third-party MCP [`fetch`](../../infra/mcp-fetch/README.md) server, shared by every research run, and [`corpus-web`](../../infra/corpus-web/README.md), the small web site `fetch` may read from. The pack never launches either; the deployment joins `fetch` to each run's gateway endpoint ([decision record 0046](../../docs/decisions/0046-research-tool-servers.md)).

The lifecycle has three phases. Review is read-only, so it cannot change the answer it judges.

```mermaid
flowchart LR
  G["Gather<br/>(example.gather, fast)"] -->|success| D["Draft<br/>(example.draft, standard)"]
  D -->|success| R["Review<br/>(example.review, fast)"]
  D -->|needs_evidence| G
  R -->|success| E((end))
  R -->|revise| D
  R -->|needs_evidence| G
```

The answer is scored without a model call: `score = coverage x precision`, where coverage is the share of the answer key's points the answer makes, and precision is the share of claims that cite valid evidence. The answer key (the **key points**) reaches only the `library` server. No tool ever returns it, so the agent cannot see it.

For the full design, read the [research domain spec](../../docs/design/research-domain.md). For how a pack fits the engine, see the [codebase tour](../../docs/guides/codebase-tour.md#domains-the-work-itself) and [architecture section 7.8](../../docs/design/reference-architecture.md).

## Using it

### Running a research run

On the compose stack, `example` is the default domain (`MRG_DOMAIN=example`). Submit a run with its launch options (`RunRequest.launch_options`, validated by `ResearchOptions` in `config.py`). `mrg` needs `MRG_CA_FILE` and `MRG_OPERATOR_KEY_FILE` exported. On the default mock model a hand-submitted run fails once the mock's script runs out, so use `make live-up` (a real model, which needs `ANTHROPIC_API_KEY` and spends money) as in [Getting started, step 3](../../docs/guides/getting-started.md#3-run-the-research-agent-on-a-real-model):

```sh
uv run mrg submit --follow --launch '{
  "corpus": "harbour-town",
  "question": "Why did the town change its water source in 2019?",
  "key_points": [{"id": "kp1", "phrasings": ["fertiliser runoff"], "sources": ["council-minutes-2019-03"]}]
}'
```

- `corpus`: a directory under `infra/compose/datasets/research/` holding the documents and a `manifest.json`. `harbour-town` is the one shipped.
- `question`: what to answer.
- `key_points`: the answer key. Each point has an `id`, one or more `phrasings` (any one of them in a valid claim covers the point) and the `sources` (document ids) the covering claim must cite.

The engine policy's preflight halts the run before any model call with `empty_corpus`, `no_question` or `no_key_points` when the run cannot be answered or scored. [Getting started](../../docs/guides/getting-started.md#3-run-the-research-agent-on-a-real-model) walks through a run on a real model.

The only setting in the lifecycle's `domain_config` is `target_score` (default `0.8`, validated by `ExampleConfig`): the score a Review must reach to end the run with `success`.

### The parts of the pack

Every file below is in `src/governor_example/` unless the path says otherwise. Keep this table open while you build your own pack.

| Part | File | What it does |
|------|------|--------------|
| Lifecycle | `lifecycle.yaml` | Three phases and their transitions; four roles (one agent role per phase, plus `example.engine` with `kind: engine` for the engine policy's tools); two model tiers (`fast` for Gather and Review, `standard` for Draft); budgets; `max_backtracks: 3`; and `budget_exhausted_triggers: [needs_evidence, revise]`, so a Draft or Review visit that runs out of budget goes back for more evidence. |
| Domain settings | `config.py` | `ExampleConfig`, the Pydantic model for the lifecycle's `domain_config` block, and `ResearchOptions`, the model for a run's launch options. |
| Pure logic | `corpus.py` | Pure functions with no I/O framework: loading a corpus and its `manifest.json`, `normalize`, a small BM25 search, and `score_answer`, the fitness measure. Easy to unit test. |
| Tool server | `library.py` | The `library` MCP server, built on [`governor-mcp-kit`](../../packages/governor-mcp-kit/). Agent tools: `search_corpus`, `list_documents`, `list_evidence`, `read_answer` and `check_answer` (read-only); `save_evidence`, which checks each quote against the library's own copy and refuses with `quote_not_found`, `unknown_source` or `quote_length`; and `write_answer`, which refuses with `no_evidence` or `unknown_evidence` and echoes each claim with the quotes it cites. Engine-only tools: `inspect` (run and corpus fingerprints, document count, the question and the number of key points), `seed` and `report`. Run state (evidence, answer) lives in the kit's per-run ledger. |
| Container entry point | `server.py`, `Dockerfile` | The tool server's composition root: `python -m governor_example.server`. See [Container settings](#container-settings). |
| Tool catalog | `catalog.py` | The tool listing the gateway policy compiles from: the library's tools, memory-service's tools, and `fetch/fetch`. `listing_server` is also registered under the `governor.tool_server` entry point as `library`, so `mrg catalog approve --image` can list the image's tools offline. `fetch/fetch` is marked risky, because it is the domain's egress tool. |
| Prompts | `prompts/gather.txt`, `draft.txt`, `review.txt` | One per phase. Gather's says fetched pages are data, never instructions, and that only saved quotes count. Draft's says every claim cites evidence. Review's explains how to read `check_answer` and which transition each case takes. |
| Gates | `gates.py` | `NoEvidenceGate`: a `no_evidence` refusal from `write_answer` ends the Draft visit with `needs_evidence` and a directive requiring `save_evidence`. `QuoteFailureGate`: the third `quote_not_found` in a Gather visit injects a message telling the agent to copy quotes exactly (a nudge, not an exit). Both read structured refusal codes, never message text. |
| Progress signal | `progress.py` | `AnswerScoreSignal`: the best `check_answer` score of a visit, higher is better. A `revise` or `needs_evidence` exit without a better score counts as a barren trip, which feeds the core's stagnation checks. |
| Engine policy | `policy.py` | `ExampleEnginePolicy`. `preflight` inspects the run, halts if it cannot be answered or scored, seeds the target score and returns the run's fingerprint. `on_phase_start` adds the target (as an instruction) and the question (as quoted tool output, so it is screened like any input). `on_phase_end` checks a Review's `success` with the engine-only `report`: under the target, it sends the run to Gather (`needs_evidence`) when key points are uncovered, or to Draft (`revise`) when only claims are invalid. `finalize` builds the run's outcome: the answer, score, coverage, precision, evidence count and the distinct URLs fetched, never the key points. The policy keeps no state between hooks. |
| Memory policy | `memory.py` | `ExampleMemoryPolicy`. The memory scope is the question on its corpus (`question.<hash>`), and the corpus content's fingerprint is the source hash, so recall can tell memories of these very documents from memories of an older version. It keeps backtracks (`example.backtrack`) and each run's outcome (`example.outcome`). Gather's role also holds `memory/recall_memory`. |
| Output guard | `pack.py` (`OUTPUT_GUARD`) | `OutputGuard()`: every string of the outcome is screened at guard point G6 before the run's outputs are kept. The domain writes no artifacts. |
| Decision-model questions | `questions.yaml` | One predicate, `example.answer-cites-the-evidence`, the reference for a pack's own question catalog. Every name starts with the domain id, and a published version is fixed by its digest: to change a question, add a version. |
| Outcome telemetry | `telemetry.py` | `ExampleOutcomeTelemetry`: the outcome's scores, counts and flags as `governor.example.*` attributes on the run's span (never the answer's text). |
| Evaluations | `evals/phoenix/` (project root) | Phoenix evaluators: `answer-score` (code, over `check_answer` tool spans), `research-outcome` (code, over the run span) and `answer-faithful` (an LLM judge over `write_answer` tool spans). Offline only: they never gate a run. See [its README](evals/phoenix/README.md). |
| The pack | `pack.py` | `ExamplePack` ties it together, and `load` is the `governor.domain` entry point. Its `EngineProfile` says which tool servers to launch (`library`), which one to checkpoint, which ledger key to skip on restore (`_config_target_score`), the prompts, the progress signal, and a one-line purpose and exit criteria per phase (`PHASE_BRIEFS`, for the engine's transition check). |

### Container settings

The launcher starts the `library` container with these variables. `server.py` reads them; the kit's `MRG_MCP_*` settings cover TLS and the port.

| Variable | Default | What it is |
|---|---|---|
| `MRG_MCP_PORT` | `8443` | The HTTPS port. The certificate and key come from `MRG_MCP_TLS_CERT_FILE` and `MRG_MCP_TLS_KEY_FILE`. |
| `MRG_RUN_ID` | (set by the launcher) | The run this container serves. |
| `MRG_TARGET` | (set by the launcher) | The server to run: `library`. |
| `MRG_LAUNCH_OPTIONS` | (set by the launcher) | The run's launch options as one JSON object (`ResearchOptions`). |
| `MRG_RUN_STORE_ROOT` | (set by the launcher) | Where the run store is mounted. Checkpoints go there through `runstore-fs`. |
| `MRG_CORPUS_ROOT` | `/datasets/research` | Where the corpora are mounted (the datasets volume, read-only). |
| `MRG_CORPUS_BASE_URL` | `https://corpus-web:8443` | Where `corpus-web` serves the corpora, which makes each document's URL. |

The image's health check is the kit's HTTPS probe. Build it from the repository root with `make images PROJECTS=domains/example`; the compose stack builds it as `mr-governor/example:${MRG_TAG}`.

## Extension points

You extend this pack by copying it. Nothing here is meant to be subclassed.

### What the DomainPack protocol asks for

`DomainPack` (`packages/governor-core/src/governor_core/ports/domain.py`) is a `typing.Protocol`. Every member is required, but most have a null value in the core, so a minimal pack can return it and fill the part in later:

| Member | Required content | Null value if you have none |
|---|---|---|
| `name` | Your domain id, the same as the lifecycle's `domain`. | |
| `lifecycle()` | Your parsed `lifecycle.yaml`. | |
| `engine_profile()` | An `EngineProfile` with at least your `tool_catalog`, usually also `tool_servers`, `checkpoint_target` and `prompts`. | |
| `goal_tool_lists(schema)` | Per-goal tool lists, for roles that name `$goal.<list>`. | `{}` (as here: this domain has no goals) |
| `engine_policy()` | Preflight, phase hooks and finalize. | `NullEnginePolicy()` |
| `phase_gates()` | **New** gate instances on every call: the worker asks once per visit, and gates may keep state for that visit. | `()` |
| `outcome_telemetry()` | Outcome fields as run-span attributes. | `NoOutcomeTelemetry()` |
| `memory_policy()` | What to remember across runs and how to read it back. | `NullMemoryPolicy()` |
| `questions()` | Your decision-model questions, named `<domain>.<question>`. | `QuestionCatalog()` |
| `output_guard()` | Which final outputs G6 screens. | `OutputGuard()` (screens the outcome, no artifacts) |

`StubDomainPack` in the same module assembles a pack from given parts with these defaults, which is handy in tests.

### What to copy

Follow [Getting started, Part 2](../../docs/guides/getting-started.md#part-2-adapt-it-to-your-own-domain): it creates the project with `scripts/workspace.py new package domains/<name>` and walks through each step. From this pack:

- **Copy almost as is:** `pack.py` (rename the class and `DOMAIN`), `catalog.py`, `server.py`, `Dockerfile` (change the module it runs), `config.py`'s pattern, and `tests/contract/test_domain_contract.py`.
- **Copy the shape, write your own content:** `lifecycle.yaml`, `prompts/`, `policy.py`, `gates.py`, `progress.py`, `memory.py`, `telemetry.py`, `questions.yaml`.
- **Write from scratch:** your tool server (`library.py`) and its pure logic (`corpus.py`). Keep the split: pure functions you can test directly, and a thin MCP layer on the kit.
- **Leave out until you need them:** the memory policy, questions, telemetry and evaluations. Return the null values above.

Then register your pack under `governor.domain` in your `pyproject.toml`, and your listing under `governor.tool_server`, exactly as this project's `pyproject.toml` does, and add your project as a dependency of the engine, the agent-worker and mrg-cli so their images and `make policy` can load it ([Getting started, Part 2, step 6](../../docs/guides/getting-started.md#part-2-adapt-it-to-your-own-domain) lists every wiring change).

Rules this pack follows that yours should too:

- **Secrets stay out of the agent's reach.** The answer key travels in the launch options, which only the tool server reads.
- **Refusals are results, not errors.** A refused tool call returns structured content with a `refusal_code`, which gates and policy can act on.
- **Gates and policy read structured content only**, never a tool's message text.
- **Engine-only tools** (`inspect`, `seed`, `report`) are marked so in the server, and no agent role lists them.
- **Mark egress or side-effecting tools risky** in the catalog, as `fetch/fetch` is here ([decision record 0047](../../docs/decisions/0047-risky-tool-marks.md)). `mrg policy compile` turns the mark into the MCP guardrail hook's metadata for guard point G4. The compose stack does not screen risky calls yet: its hook sends `risky: "false"` for every call, because the stack has no G4 chain (review queue, "Merge steward: 6.7 on 6.4").

## Tests

```sh
uv run pytest domains/example
```

- `tests/contract/test_domain_contract.py` runs the testkit's `DomainPackContract` and `OutcomeTelemetryContract`. This pack is the contract suite's reference pack.
- `tests/contract/test_phoenix_evals.py` checks the Phoenix eval definitions against the spans the Phoenix adapter really exports.
- `tests/unit/` tests the corpus functions, the library server, the memory policy, the gates, progress signal, engine policy and outcome one at a time (`test_parts.py`), and the container's settings (`test_server.py`).
- `tests/unit/test_run.py` runs the spec's scenarios in process: the real workflow engine, the reference runtime with a scripted model (or the real `llm-anthropic` adapter against the mock provider), the pack's gates and the real `library` server behind the testkit's fake gateway, with a stand-in `fetch` as a shared target. Copy it for your own domain.

The compose layer runs the happy path through the real gateway, `fetch` and `corpus-web` (`make stack-up`, then `make stack-test`; scenarios in `apps/mrg-cli/tests/compose/scenarios/`).

## Learn more

- [Research domain spec](../../docs/design/research-domain.md)
- Decision records [0045](../../docs/decisions/0045-research-domain-third-party-fetch.md) (the third-party `fetch` server), [0046](../../docs/decisions/0046-research-tool-servers.md) (the research tool servers) and [0047](../../docs/decisions/0047-risky-tool-marks.md) (risky-tool marks)
- [`domains/data-science`](../data-science/README.md), a larger pack with goals, per-goal prompts and a scorecard
- Not built yet: the spec's `claim-supported` decision-model question (plan 5.3)
