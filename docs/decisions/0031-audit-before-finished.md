# 0031. A run is finished only once its audit log is written

- **Status:** accepted (an audit-record fix; the review-queue section "Fix: the audit-settle race" asks a human to confirm the judgment calls)
- **Date:** 2026-12-28
- **Builds on:** [0019](0019-worker-engine-audit.md) (the audit recorder and its settle wait), [0030](0030-engine-api-operator-key.md) (the run API's operator key)
- **Settles:** review queue, Phase 2.6 item 14
- **Code:** `services/engine` (`runs.py`: `RunStatus.AUDITING`, `RunView.records_error`, the held `run_finished`), `packages/governor-core` (`RunResult.records_error`, set by `WorkflowEngine.run` when the summary or denials cannot be written), `apps/mrg-cli` (the new status, `records not written`, exit 1), `apps/mrg-cli/tests/live/test_live_smoke.py` (its poll for `audit.jsonl` removed)

## Context

At the end of a run the engine's `RunManager` set the run's result, then
asked the `AuditRecorder` to write `audit.jsonl`. The recorder waits up to
`GOVERNOR_AUDIT_SETTLE_SECONDS` (15) for the gateway's last access-log
export while a worker event is unbacked. The core engine publishes
`run_finished` before it returns, and the event stream ended on it. So
`GET /runs/{id}` said `finished`, and `mrg submit --follow` returned, before
the audit log existed. A client fetching the files then (`mrg results`, the
parity suite's compose layer) could miss the audit: parity
`open_finding_discharge` failed that way once on PR #67, and the live smoke
test polled `mrg results` until `audit.jsonl` appeared. A failed audit
write was only logged, and a failed summary write too, so a run could look
finished and complete with its records lost.

## Decision

1. **A run is `finished` only once its records are written.** When the
   engine returns, the run is `auditing` (a new `RunStatus`): its view has
   no result yet. The result is published, with `status: finished`, only
   after the recorder's flush returned or failed. The one-run slot stays
   taken while the run is auditing, since the audit is part of the run.
2. **The event stream holds back `run_finished`** until the run is
   finished, so a client that stops at the end of the stream, or at
   `run_finished`, finds the audit log.
3. **A record that could not be written is visible.** `RunView` carries
   `records_error`: `audit: <error>` when the recorder's write raised, and
   `records: <error>` when the engine could not write the summary or
   denials (the core puts that on `RunResult.records_error`, a field that is
   never serialized, so the stored summary is unchanged). `mrg` prints
   `records not written: ...` and exits 1 for it, on `--follow`, `status`
   and `results`. A call log the recorder cannot read is still written into
   the audit itself (`call_log_error`), as before.
4. **No test waits for the audit any more.** The live smoke test's poll is
   gone: one `mrg results` must find `audit.jsonl`.

Alternative not taken: keep `finished` as it was and report the audit as
pending (a flag on the view), as review queue 2.6 item 14 also offered.
Every client would then have to know to wait for the flag, which is the
bug's own shape: the first client that did not would miss the audit again.

## Consequences

- The result arrives up to the settle time later than before when a worker
  event is unbacked at the end of the run; when every event is backed the
  flush reads the call log once and returns.
- A client that waited for `status == finished` keeps working. A client
  that matched only `running` sees `auditing` for that window.
- Runs an earlier engine process finished are not in this process's
  memory: `mrg results` still fetches their files from the run store, and
  those files were written before that process reported them finished.
