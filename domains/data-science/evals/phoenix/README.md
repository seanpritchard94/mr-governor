# Phoenix evaluator definitions

Reference copies of the server-side evaluators attached to the `governor`
project in Arize Phoenix (v23), ported from GOVERNOR's `evals/phoenix/`
(plan 1.6). Nothing here is imported by the application; the contract tests
run them. Phoenix holds the live copy; these files record what it was
set to so it can be reviewed, diffed and recreated.

| Path | Contents |
|---|---|
| `manifest.json` | One entry per evaluator: description, span filter, sampling, output config, and for judges the model and output tool |
| `code/*.py` | Source of each code evaluator, as stored in Phoenix |
| `judges/*.prompt.md` | System and user prompt of each LLM judge (`{{input.*}}` and `{{output.*}}` are Phoenix mustache variables) |

Phoenix ids are left out on purpose, because they differ per server.

## What they read

The spans follow the span contract in `governor_core.telemetry`, which keeps
what these evaluators read in GOVERNOR. The engine writes each phase span:
`input` (phase, available transitions, inbound directive, open findings,
prior attempts), `output` (reasoning, transition, directive, tool log) and
the `governor.phase.*` attributes. Judge-readable spans need the adapter's
`capture_content: full`, because truncation would cut the JSON.

Two other span types are scored by code evaluators:

- The `governor.workflow` run span (`workflow-outcome`,
  `workflow-best-model-stale`) reads the run's termination reason and
  backtrack count (from the core) and the target score, configured metric,
  best-seen metric values and stale-model reason (from this pack's
  `governor_data_science.telemetry`, mapped from `domain_outcome`).
- `grid_search` and `optuna_search` tool spans (`tuning-cv-holdout-gap`)
  parse the "Test <metric>: x (CV mean: y)" line of the result. Tool spans
  are named by the bare tool name, with the target in
  `governor.tool.target`, so `name == 'grid_search'` still matches.

`phase-directive-outcome` reads `governor.phase.enforced_required_tools`, the
inbound directive's required tools that the phase's role grants, and
`governor.phase.unmet_required_tools`, those with no successful call in the
visit. The engine computes both from the visit's tool-call events, so they
cover every call, while the span's tool log holds only the newest 40.

Differences from GOVERNOR's spans:

- Tool names in the directive, the tool log and the required-tool lists are
  qualified (`ds-tools/resample`), as mr-governor's directives are.
- The tool log's `args` and `result` are the tool-call events' previews
  (at most 300 characters each), written by the worker.
- Phase spans also carry `governor.phase.visit`, `turns`,
  `budget_exhausted`, `exited_by` and `override_reason`.

The contract tests (`tests/contract/test_phoenix_evals.py`) build each kind
of span the way the services do, export it through the Phoenix adapter, and
check that every filter selects exactly the spans it was written for, that
every code evaluator scores them, and that every judge's template variables
bind. A new definition must be added to the test's `TARGETS`.

## Recreating one

1. Code evaluator: create it with the source from `code/` and the output config
   from the manifest, then attach it to the project with the manifest's filter.
2. Judge: create a prompt (ANTHROPIC, CHAT, MUSTACHE) from the `.prompt.md`
   sections with the manifest's `output_tool` as its only tool and
   `tool_choice` set to that function, and the manifest's `model` (thinking
   disabled). Without the tool, every evaluation fails with "Evaluator
   prompts require tools". Then create the evaluator on that prompt version
   and attach it to the project.

Evaluators only score spans that arrive after they are attached, and failed
evaluations are not retried.

## Engine overrides

The phase span stays open until the engine has run the pack's
`on_phase_end` (early backtrack on a missing target metric, wide dataset,
the resample rule), so its trigger, target, direction and directive are the
transition that happened.
`governor.phase.transition_overridden` is true when `on_phase_end` changed
the trigger or the directive, and `governor.phase.specialist_trigger` then
keeps the visit's own trigger.
An overridden span pairs the engine's trigger and directive with the
specialist's reasoning, so `transition-justified` and `directive-sound` may
score it low. Filter on `transition_overridden` to separate those cases.

## Status

As GOVERNOR's last runs left them (as of the port, 2026-12-27; no mr-governor run has been scored yet):

- `phase-directive-outcome` supersedes `phase-success-with-open-findings`
  for phases with an inbound directive: it counts a required tool as met
  only when it returned a non-error result, where the engine accepts any
  call, including a refused one.
- `phase-success-with-open-findings` over-flags. `phase-reasoning-length` is
  uninformative (always "substantive"). `phase-deferral-language` is a keyword
  heuristic.
- The judges are not validated against human labels. They run on Haiku 5.5
  with thinking disabled, a forced output tool and `max_tokens` 512. They
  used to run on Sonnet 5.5, which cannot disable thinking: its calls ran
  with `tool_choice` auto, wrote a long prose review before the tool call
  and hit the 1024-token cap, so 61 of 149 calls (41%) returned no label,
  and judging a run cost about 11 times the run. A preview of the Haiku
  judges on the same 123 spans labelled all of them. Where both labelled a
  span, the labels matched on 52 of 88 and were never at opposite ends of
  the scale; Haiku is stricter on `transition-justified`.
- Left out: two throwaway probes (`probe-span-view-*`) and three superseded
  counters (`phase-tool-errors`, `phase-repeated-refusals`,
  `phase-invalid-trigger`), disabled in Phoenix.
