# 0023. Memory triage in memory-service

**Status:** Accepted · **Date:** 2026-12-28 · **Subphase:** 5.6 · **Builds on:** [0017 (memory-service)](0017-memory-service.md), [0035](0035-decision-policies-and-calibration.md)

## Context

Plan 5.6: for each write, memory-service asks whether the item is durable and specific, then stores or drops it, after redaction (4.1) and, from 6.5, after G5's classifier. Architecture 7.3's table gives the use's failure behaviour as "return an error, so the engine's outbox retries later". 5.4 shipped `DecisionUse`, the calibration gate and provisional records for `memory.durable-specific@v1` on `jev-1.16.0` and `claude-haiku-5-5`, and left each use to build its `DecisionUse` in its own composition root (review queue, 5.4 item 16), with escalation sources as plain clients (5.4 item 20). Provisional records cannot back a use that can deny.

## Decision

1. **One use, one question.** `governor_memory_service.triage` builds a `DecisionUse` named `memory-triage` for `memory.durable-specific@v1`, read as adverse when false, with `core_calibration_records()` merged with an optional deployment directory. Its policy (`triage_policy`): clear stores; adverse drops (`deny`); uncertain and refused escalate to the judge when one is wired, else flag; an escalation that settles nothing flags; `on_unavailable` is proceed.
2. **Modes.** `advisory` is the default: a drop becomes a flag, so every item is stored and the tool result and span say what triage found. `shadow` stores everything silently. `enforce` drops, and the calibration gate refuses to start it on the shipped provisional records, so nothing is dropped until real labelled spans calibrate the question.
3. **Failure.** The use is fail-closed. An enforcing use whose chain has nothing left to answer raises, and the write is an error result (`triage_unavailable`) that the outbox retries, as 7.3 says. An advisory or shadow use cannot block (5.4's rule), so when nothing answers it stores the item and the span records `unavailable`. Any other exception from triage (a request error, a bug) also refuses the write, in every mode: an error is never read as a verdict.
4. **A drop is a success**: `{"stored": false, "id": null, "triage": {...}}`, not an error, so the outbox does not retry an item triage rejected.
5. **What triage sees** is the redacted content alone, the form the provisional records were fitted on: no kind, evidence or scope. It runs after the item is built (so an empty redaction is refused first) and before the store.
6. **Spans.** Each write is a `memory.remember` span (`TOOL`) with the run id, idempotency key, kind, redaction count, whether it was stored and triage's action; triage's `decision.memory-triage` span nests inside it, so a drop traces back to its write. memory-service gains a `monitor` setting (fail open, `none` by default) and flushes it on shutdown.
7. **Shared source wiring moves to the core.** `governor_core.decisions.sources` holds `DecisionSourceSettings`, `build_decision_sources` (each name built once, the escalation source a plain client, a name configured twice differently refused) and `calibration_catalog`. They take the composition root's `Resolver` and registry, so only a composition root calls them. 5.5's engine wiring (unmerged when this was written) has the same code locally and should switch to these.

## Consequences

- Triage is off unless `GOVERNOR_TRIAGE` is set, and the compose stack does not set it: memory-service is on the internal `memory` network with the gateway, and the stack's LLM listener does not yet take decision callers with their tokens (3.3). Turning it on in compose is a follow-up once that route exists. (Done in record 0048: the live stack turns it on through a memory-decisions listener on the `memory` network.)
- Each write costs one decision call (and a judge call on a refusal or an uncertain answer). A write the store already holds under its idempotency key is asked again, because the `MemoryStore` port has no lookup by key; the answer does not change what is stored.
- Live check (2026-12-28, loopback agentgateway v1.8.1): eight new items (four durable, four transient) through the real Presidio guard and the real adapters. Jev separated them cleanly (risk 0.04 to 0.12 for the durable items, 0.97 to 1.0 for the transient ones); advisory flagged the four, enforce (Jev's thresholds presented as calibrated, a test fiction) dropped them; with Jev unreachable the judge answered every item the same way (0.07 to 0.15, 0.92 to 0.95). A person's name was redacted before triage saw the item.
