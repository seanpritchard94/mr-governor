# Phoenix evaluator definitions (research domain)

Reference copies of the server-side evaluators for the research domain's
runs in the `governor` Phoenix project (plan 8.3, research-domain spec
section 6). Nothing here is imported by the application, and nothing here
gates a run: the fitness measure that gates a run is the library's own
deterministic score. The contract tests (`tests/contract/test_phoenix_evals.py`)
check each filter against spans built the way production builds them, and
run each code evaluator. The layout is the data-science pack's
(`domains/data-science/evals/phoenix`).

| Evaluator | Kind | Span | What it reads |
|---|---|---|---|
| `answer-score` | code | the `check_answer` tool span | the library's "Score s: coverage c, precision p" line |
| `research-outcome` | code | the `governor.workflow` run span | `governor.termination_reason` and the pack's `governor.example.*` attributes |
| `answer-faithful` | LLM judge | the `write_answer` tool span | the claims (its input) and the stored answer with each claim's cited quotes (its output) |

The judge reads the tool span's whole output, so it needs the Phoenix
adapter's `capture_content: full`. As of 2026-12-28 none of these has been
attached to a live Phoenix server: `{{output}}` binding a tool span's plain
text output is from Phoenix's template rules, not yet checked on a server
(review queue, Phase 8.3).
