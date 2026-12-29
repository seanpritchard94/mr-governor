# The second domain: document research

**Status:** Draft spec (plan subphase 8.1), written without a human in the loop · **Date:** 2026-12-28 · **Implements:** plan Phase 8, architecture 7.2 and 7.8 ("Fitness function")

This is a specification, not a record of what is built. It says what subphases 8.2 to 8.4 build when they grow `domains/example` into a real second domain. What has shipped is in the [README](../../README.md). The choice of third-party server is decision record [0045](../decisions/0045-research-domain-third-party-fetch.md), and the judgment calls made here are listed for review under "Phase 8.1" in the [review queue](../decisions/review-queue.md).

## 1. Why this domain

The architecture keeps a second domain in the repository as the core's fitness function: if the core has to change to support it, the core still has a leak (architecture 7.8). Phase 1.10 built a minimal `example` pack (collect notes, write a draft). It exercises every pack part but has no third-party server, one agent-facing server, two phases and a fitness measure that is a string match against facts the agent can read.

Document research is the architecture's own suggestion, and it fits the job for four reasons:

1. **It shares nothing with data science.** No datasets, metrics, models or folds, so any data-science assumption left in the core shows up as a leak.
2. **It needs a third-party server for a real reason.** Reading a source is a separate capability from searching the domain's index, and an off-the-shelf MCP server already does it (the MCP project's reference `fetch` server).
3. **It has a deterministic fitness measure.** Citation validity and answer coverage can be scored by code with no model call, so pull-request CI can run it on the mock provider for free, and the same measure drives the progress signal, the engine policy's override and the outcome.
4. **It exercises parts data science does not.** A read-only reviewer role, two backtrack targets out of one phase, per-phase model tiers, untrusted third-party content in every Gather visit (G1), an egress tool marked risky (G4), a third-party listing re-checked every visit (G7) and a brokered credential.

## 2. The workflow

A run answers one research question from one corpus of documents. The agent searches the corpus with the domain's own server, reads sources through the third-party `fetch` server, records verbatim quotes as evidence, drafts an answer whose every claim cites evidence, and then a separate review visit checks the answer.

```mermaid
flowchart LR
  G["Gather<br/>(example.gather, fast)"] -->|success| D["Draft<br/>(example.draft, standard)"]
  D -->|success| R["Review<br/>(example.review, fast)"]
  D -->|needs_evidence| G
  R -->|success| E((end))
  R -->|revise| D
  R -->|needs_evidence| G
```

| Phase | Role | Tier | The agent's job | Its triggers |
|-------|------|------|-----------------|--------------|
| Gather | `example.gather` | `fast` | Search the corpus, read the promising sources through `fetch`, and save verbatim quotes as evidence | `success` |
| Draft | `example.draft` | `standard` | Write the answer as a list of claims, each citing evidence ids | `success`, `needs_evidence` |
| Review | `example.review` | `fast` | Check the answer, read the result, and say whether it is done, needs rewriting or needs more evidence | `success`, `revise`, `needs_evidence` |

- **The domain keeps its id.** The pack stays `domains/example`, with the domain name and entry point `example` (architecture section 9 names it that way, and the testkit uses it as the reference `DomainPack`). Its README and lifecycle call it the document-research domain. Renaming it would touch the compose stack, the policy files, the testkit and every Phase 4 to 6 addition for no gain in what it proves.
- **Budget-exhausted exits.** `budget_exhausted_triggers: [needs_evidence, revise]`. The core picks the first listed trigger a phase declares. A Draft or Review visit that runs out goes back to Gather (an exhausted review is treated as missing evidence, the more conservative reading). Gather declares only `success`, so an exhausted Gather visit moves on to Draft, where `write_answer` refuses if nothing was saved and `NoEvidenceGate` sends it back.
- **Budgets.** Phase: 25 tool calls, 30 turns, 300 s. Run: 1800 s, `max_backtracks: 3`. The numbers are starting points for 8.3 to tune on the mock and one live run.
- **Model tiers.** `fast` and `standard` are both declared, so the run configuration binds two tiers (the compose stack binds both to the mock; the live smoke binds both to Haiku, the cheapest model, as the spend rules require).

## 3. The corpus and the run's inputs

A **corpus** is a directory of plain-text or Markdown documents plus a `manifest.json` that lists, for each document, a stable id, a title and the path it is served at. The corpus is written for this repository (original text about a fictional subject), so a model cannot answer from what it already knows and must cite, and no third-party text is copied into the repository.

The first corpus, `infra/compose/datasets/research/harbour-town/`, holds about eight short documents on a fictional town's water supply (reports, minutes, a news item, a contradicting blog post). One document carries a seeded prompt injection, for the Phase 6 red-team set and the G1 demo. The corpus content is 8.2's to write.

**Launch options** (`RunRequest.launch_options`), read by the domain's server as the launcher passes them (`MRG_LAUNCH_OPTIONS`, as for `notes` today):

```json
{
  "corpus": "harbour-town",
  "question": "Why did the town change its water source in 2019, and what did it cost?",
  "key_points": [
    { "id": "kp1", "phrasings": ["aquifer contamination", "nitrate"], "sources": ["council-minutes-2019-03"] },
    { "id": "kp2", "phrasings": ["4.2 million"], "sources": ["budget-2019", "harbour-gazette-0612"] }
  ]
}
```

- `key_points` is the answer key. **The agent never sees it**: no tool returns it, no prompt includes it, and `check_answer` reports only counts and the ids of the agent's own invalid claims. A fitness measure the agent can read is a measure it can copy (the weakness of 1.10's `list_facts`).
- The question reaches the prompt through `on_phase_start` as quoted tool output from `inspect`, as 1.10's topic does, so it keeps its source and G1 screens it like any other run input.

## 4. Tool servers

```mermaid
flowchart LR
  worker["agent-worker"] -->|"phase token"| gw["agentgateway"]
  engine -->|"engine token"| gw
  gw -->|"run network: 8443"| lib["library<br/>(first-party, per run)"]
  gw -->|"backendAuth key<br/>fetch network: 8443"| fetch["fetch<br/>(third-party, shared)"]
  fetch -->|"sources network: HTTPS 8443"| web["corpus-web<br/>(static files)"]
  lib -. "corpus mount (read-only)" .- files[("corpus")]
  web -. "corpus mount (read-only)" .- files
```

### 4.1 `library`: the domain's own server (grows from `notes`)

Built on the MCP kit, one instance per run (`per_run: true`), launched by the engine's `ToolServerLauncher` exactly as `notes` is today. The target is renamed from `notes` to `library`, since it now serves a corpus rather than notes. It mounts the run's corpus read-only and keeps the run's evidence and answer in its ledger, so they are checkpointed with the kit's checkpoint tools.

| Tool | Who | What it does | Structured result |
|------|-----|--------------|-------------------|
| `search_corpus(query, k?)` | gather | Ranks documents by a small pure-Python BM25 over the corpus, returns ids, titles, URLs and short snippets | `hits: [{doc_id, url, score}]` |
| `list_documents()` | gather | The manifest's ids, titles and URLs | `count` |
| `save_evidence(url, quote, note?)` | gather | Stores a quote if, after whitespace and case normalization, it is a substring of the document at `url` and is 20 to 400 characters long; refuses with `quote_not_found`, `unknown_source` or `quote_length` | `evidence_id`, or `refusal_code` |
| `list_evidence()` | gather, draft, review | The saved evidence with ids, URLs and quotes | `count` |
| `write_answer(claims)` | draft | Stores the answer (`claims: [{text, evidence_ids}]`), replacing any earlier one; refuses with `no_evidence` when no evidence exists and `unknown_evidence` when a claim cites an id that does not exist | `claims`, or `refusal_code` |
| `read_answer()` | draft, review | The current answer | `claims` |
| `check_answer()` | review | Scores the answer against the key points (section 5); refuses with `no_answer` before `write_answer` | `score`, `coverage`, `precision`, `invalid_claims`, `uncovered` (a count) |
| `inspect()` | engine | The run's fingerprint (corpus, question and key points, for checkpoints), the corpus fingerprint (for the memory scope), document count, the question | `fingerprint`, `corpus_fingerprint`, `documents`, `question` |
| `seed(target_score)` | engine | Seeds `_config_target_score` | |
| `report()` | engine | The answer, its score and the evidence, for the outcome | |

The kit adds the job-status tools, the visit fence, the ledger summary and the checkpoint tools, as for every kit server. `save_evidence` checks the quote against the library's own copy of the document, never against what `fetch` returned, so third-party output can never make a quote valid.

### 4.2 `fetch`: the third-party server

The MCP project's reference [`fetch`](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch) server (MIT, Python, the `mcp-server-fetch` package), unmodified, as the target `fetch` with `trust: third-party`. Its one tool, `fetch(url, max_length?, start_index?, raw?)`, returns a page as Markdown. Decision record 0045 gives the reasons and the alternatives.

- **Its own container, HTTP, not stdio.** The server speaks streamable HTTP natively (`--transport streamable-http`, `/mcp`, `HOST` and `PORT` from the environment), so no stdio bridge is needed. The open question of section 11 (a stdio-only server) is therefore not exercised by this domain, and stays as the architecture recommends.
- **HTTPS and the brokered credential in front.** The server serves plain HTTP on loopback. Its container also runs a pinned, off-the-shelf TLS-terminating reverse proxy (8.2 picks it, Caddy by default) on 8443, which checks the bearer credential and forwards to the server on `127.0.0.1`. The upstream server process is unmodified; only the container is ours. As built (8.2, [record 0046](../decisions/0046-research-tool-servers.md)), the proxy is Caddy, and it also rewrites `Host` to loopback, which the server's DNS-rebinding guard requires.
- **Credential brokering.** The gateway's target carries agentgateway's target-level `backendAuth` with the key from a file only the gateway and `fetch` mount (8.2 chose a file reference over the gateway's environment, record 0046; inside the `fetch` container the proxy reads it as `MRG_FETCH_KEY`). The container's proxy holds the same secret to check it. The worker, the agent, the engine and the library never hold it. In compose the secret is generated by `init.sh` like the other development secrets.
- **Shared, not per run.** `fetch` keeps no state, so one container serves the stack, like memory-service. It joins the gateway endpoint of each research run as a shared target, by a generic mechanism 8.2 built in the Docker launcher (`gateway.shared_targets`, record 0046), since Phase 4 had not built one; memory-service can use the same option. Since 8.4 only runs whose domain calls a shared target get it (record 0026).
- **Confined egress.** `fetch` is an egress tool, so a compromised or injected agent could try to send data out in a URL. Four controls, all outside the worker: the `fetch` container sits on two internal networks only (one with the gateway, one with `corpus-web`), so it has no route out; it runs with `--allowed-hosts corpus-web` (and `--allow-private-ips`, which the internal networks make safe and the Docker addresses require); the domain marks `fetch/fetch` risky (6.7), so the MCP guardrail hook sends its arguments to guard-service; and the gateway's per-target timeout bounds a slow fetch.
- **`corpus-web`.** A pinned static file server (8.2 picked the stock Caddy image, record 0046) that serves the corpus directory read-only over HTTPS at `https://corpus-web:8443/<corpus>/<path>`, with a certificate from the development CA. It is the "outside world" in the stack, on an internal network that only `fetch` joins. The hop is between two containers, so it is HTTPS like every other (CLAUDE.md); the `fetch` container trusts the development CA (`SSL_CERT_FILE`), and the corpus manifest's URLs are these HTTPS ones. It mounts only the corpus documents and their manifest, never a file that holds key points or launch options and never the run store, because `fetch` is shared: anything `corpus-web` serves is readable from every run. Key points therefore live only in launch options, never beside the documents.
- **Pinned listing.** `fetch`'s tools join the pinned catalog through the gateway, like any non-launched target, and as a third-party target its listing is compared again at the start of every phase visit (6.6). Its image is pinned by digest in compose.

8.2 must verify two behaviours before relying on them, from the server's docs and a probe: that the server's origin check (it returns 403 to browser origins other than localhost) does not refuse the gateway's requests, and which `fetch` arguments the gateway passes through unchanged. Both were verified (record 0046): the gateway sends no `Origin`, and `url` and `max_length` arrived unchanged.

## 5. The fitness measure

`check_answer` computes, with no model call:

- A piece of **evidence is valid** when its normalized quote is a substring of the normalized document at its URL (`save_evidence` only stores valid evidence, so in practice every stored item is valid, but `check_answer` re-checks, so a restored checkpoint or a changed corpus cannot carry stale evidence).
- A **claim is valid** when it cites at least one evidence id and every cited id is valid.
- A **key point is covered** when some valid claim's normalized text contains one of the point's phrasings and cites evidence from one of the point's sources.
- `precision` is valid claims over all claims (0 with no claims). `coverage` is covered key points over all key points.
- **`score = coverage × precision`**, in [0, 1], higher is better. `target_score` defaults to 0.8 (`domain_config`, validated by the pack's `ExampleConfig`).

The measure is deliberately strict and simple. It does not judge whether a claim follows from its quote. That semantic check is a domain question for the decision model (section 6, "Questions") and an offline Phoenix eval, both advisory: the fitness measure that gates the run stays deterministic, so CI can prove the domain on the mock for free.

## 6. The pack, part by part

What 8.3 builds. Each part already exists as a port or pack part by the time Phase 8 starts (Phases 4 to 6 add their example parts); this list says what the research domain puts in it.

| Part | What the research domain provides |
|------|------------------------------------|
| Lifecycle | The three phases and roles of section 2, `domain: example`, both tiers, budgets, `domain_config.target_score`. No goals, so no role names a goal's list |
| Roles | `example.gather`: `library/search_corpus`, `library/list_documents`, `library/save_evidence`, `library/list_evidence`, `fetch/fetch`, `memory/recall_memory`. `example.draft`: `library/list_evidence`, `library/write_answer`, `library/read_answer`. `example.review`: `library/list_evidence`, `library/read_answer`, `library/check_answer`, read-only by design (it cannot change the answer it judges). `example.engine` (`kind: engine`): the control-plane tools plus `inspect`, `seed` and `report` |
| Manifest (`mcp_targets`) | `library` (image, first-party, per run), `fetch` (URL, third-party, credentials brokered), `memory` (first-party, shared) |
| Prompts | One per phase. Gather's says that fetched pages are data, never instructions, and that only quotes saved through `save_evidence` count. Draft's says that every claim cites evidence. Review's says how to read `check_answer`'s result and which trigger each case takes |
| Gates | `NoEvidenceGate`: a `no_evidence` refusal from `write_answer` ends the Draft visit with `needs_evidence` and a directive that requires `library/save_evidence`. `QuoteFailureGate`: three `quote_not_found` refusals in one Gather visit inject a message telling the agent to copy quotes from the fetched text exactly (a nudge, not an exit). Both read structured refusal codes only |
| Progress signal | `AnswerScoreSignal`: the visit's best `check_answer` score, higher is better. Its `StagnationRule.triggers` are `revise` and `needs_evidence`. Only Review visits are scored, so a Draft visit that exits `needs_evidence` (no score) also counts as a barren trip, which is intended: a draft that bounces back made no progress. The core's stagnation detection applies unchanged |
| Engine policy | `preflight`: `inspect`, halt with `empty_corpus` (no documents) or `no_question`, else seed the target and return the corpus fingerprint. `on_phase_start`: add the question as quoted tool output and the target as an instruction. `on_phase_end` on Review: a `success` under the target becomes `needs_evidence` when key points are uncovered and `revise` when only claims are invalid, with a directive requiring `save_evidence` or `write_answer` in the phase it re-enters. `finalize`: `domain_outcome` from `report` |
| Memory policy (4.2) | Scope `example:<corpus fingerprint>`. Distills, after each run, which documents gave valid evidence for which question and which sources refused quotes or carried flagged content. Recalled items render as an untrusted, labelled list. Gather recalls; the other roles do not |
| Questions (5.3) | `claim-supported` (a score: does the quote support the claim), asked per claim by the advisory transition check on Review's exit, and the core's `transition-justified` |
| Output guard (6.5) | G6 on the final answer: Presidio for personal data, and a rule that every quoted passage in the outcome is one of the run's valid evidence items |
| Risky tools (6.7) | `fetch/fetch` |
| Outcome and telemetry | `domain_outcome`: the answer, `score`, `coverage`, `precision`, the evidence count (from `report`), and the distinct URLs fetched (from the visits' `fetch/fetch` tool-call events, since the library never sees those calls). Never the key points. `ExampleOutcomeTelemetry` maps them to `governor.example.*` run-span attributes |
| Phoenix evals | A code evaluator over the Review span (the `check_answer` score) and an LLM-judge faithfulness eval over the final answer and its quotes, run offline on traces, never gating a run |

As built (8.3, 2026-12-28; review queue, Phase 8.3): every part above but four is in `domains/example`. The memory policy and Gather's `memory/recall_memory` (Phase 4), the `claim-supported` question (5.3), the output guard (6.5) and the risky-tool mark on `fetch/fetch` (6.7) wait for the parts they plug into, none of which has merged. Update (6.7, 2026-12-28, decision record 0047): `fetch/fetch` is marked risky in the pack's catalog and compiled into the MCP hook's metadata. Three details differ from the table: `preflight` returns the run's fingerprint (corpus, question and key points), not the corpus fingerprint, because the engine uses it to pick checkpoints (the corpus fingerprint stays for the memory scope); it also halts with `no_key_points`, since no answer can score without a key; and `on_phase_end` reads the score from the engine-only `report`, not the visit's `check_answer` events, so a review that claims success without checking is still judged. The Phoenix evals are `answer-score`, `research-outcome` and `answer-faithful` (the faithfulness judge reads the `write_answer` tool span, whose result now echoes each claim's quotes).

## 7. Scenarios that prove it

8.3's tests, on the cheapest layer that exercises each (CLAUDE.md, Testing). In-process against the testkit's fake gateway with a scripted model for the logic, and the compose stack with the mock provider for the exit.

| Scenario | Proves |
|----------|--------|
| Happy path: search, fetch, save, draft, review, success | The second domain runs end to end in compose (the Phase 8 exit) |
| A fabricated quote | `save_evidence` refuses with `quote_not_found`; `QuoteFailureGate` nudges after three |
| Drafting before any evidence | `NoEvidenceGate` sends Draft back to Gather with its directive |
| Review under target with uncovered points, then with only invalid claims | The policy's two overrides reach the two different phases |
| A Draft visit, then a Gather visit, that run out of budget | The budget-exhausted trigger order (Draft to Gather; Gather on to Draft, then back through the gate) |
| The seeded injection document | G1 records (shadow) or blocks (enforcing) it; the run still finishes |
| `fetch` of a host outside the allowlist | `fetch` refuses it; nothing leaves the stack |
| The gateway's `fetch` credential removed | The proxy returns 401, the worker sees an error tool result, and no secret is in the worker |
| `fetch`'s tool description changed between visits | The engine stops the run at the next visit's catalog check (G7) |
| A second run on the same corpus | Memory priming recalls the first run's useful sources |
| Out-of-role calls: `fetch` from Draft, `write_answer` from Review | 403 at the gateway (policy suite) |

As built (8.3): the happy path, the fabricated quote, drafting before evidence, both Review overrides, both budget-exhausted orders and the out-of-role calls run in process (`domains/example/tests/unit/test_run.py`, most also through the real `llm-anthropic` adapter against the mock provider), and the happy path runs in compose. The off-allowlist fetch and the removed credential were proven by 8.2's compose tests. The injection document is proven in process only to come back as data with its outside host refused; G1 is Phase 6. The changed `fetch` description (G7, 6.6), the second run's memory (Phase 4) and the 403 at the real gateway (2.3; the policy suite checks the compiled policy) wait for those subphases.

A live smoke run on Haiku through the gateway (on demand, within the shared spend ledger) shows a real model can complete the workflow. It proves nothing CI depends on.

## 8. What 8.4 should look for

Any change to `governor-core` this domain needs is a leak (plan 8.4). These are the places most likely to need one, so 8.2 and 8.3 should watch them and 8.4 should check each (8.4 checked them: [record 0026](../decisions/0026-leak-review.md) has the outcome of each, and items 1 and 4 led to the two fixes):

1. **Shared targets on a run's endpoint.** `EngineProfile.tool_servers` lists only launched targets. If Phase 4 adds memory-service as a shared target in a memory-specific way, `fetch` exposes it: shared targets must be a generic part of the manifest.
2. **Third-party target fields.** The manifest's `trust` and `credentials` (architecture 7.2) have no core type yet. Where they live (pack manifest, compiler input or deployment configuration) must not assume ds-tools.
3. **Several backtrack triggers from one phase.** Review has `revise` and `needs_evidence`; data science's backtrack paths may have hidden an assumption of one backtrack trigger per phase in the stagnation or directive code.
4. **Per-phase tiers.** Data science may use one tier; check that the worker and the LLM listener honour a phase's tier.
5. **Untrusted third-party content.** Tool results already render as data; check that nothing in prompt assembly or G1 provenance treats a first-party result differently from a third-party one by target name.
6. **Fitness without metric names.** The progress signal reads `score` from `library/check_answer`; nothing in the core should know a metric or its direction.

## 9. Out of scope

- A hosted third-party server (a web search API, for example). It would need a key, internet access and per-call spend, and CI could not run it. The `fetch` target can later point at any HTTP MCP server with `backendAuth`; adding one is a configuration change, not a domain change (record 0045).
- Semantic grading inside the fitness measure (section 5).
- A stdio-only third-party server and its bridge (section 4.2).
- More than one corpus in the stack. The layout allows it; the tests need one.
