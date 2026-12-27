# 0006: The MCP kit's visit fence, job convention and checkpoint tools

**Status:** Accepted (unattended, in the review queue) · **Date:** 2026-12-27 · **Subphase:** 1.1 · **Settles:** open review findings 7, 8, 9, 10 (kit side) and 12

## Context

Architecture 7.1 has the engine call one engine-only kit tool when a visit ends, which cancels the run's jobs. Open finding 10 showed that this does not stop the finished visit's inline calls, or new calls made with its still-valid token, so a checkpoint can capture a moving ledger. Finding 9 showed that a closing handle alone can cut a multi-key write in half, and finding 12 that GOVERNOR's job results drop structured content. Decision record 0005 fixed the child-process mechanism. The engine (1.4) merged first, with `cancel_jobs`, `save_checkpoint` and `load_checkpoint` as its contract.

## Decision

1. **A visit fence, opened by the engine.** The kit adds an engine-only `open_visit(visit, sub)`. Fenced tools (every domain tool unless it is engine-only or marked unfenced) are refused with `refusal_code: visit_closed` until it is called, and again once `cancel_jobs(visit)` has closed the fence. `cancel_jobs` then cancels every unfinished job and waits for in-flight calls (a call still running after the drain timeout has its writes dropped). The engine now calls `open_visit` on every tool server before it dispatches a visit; this is an addition to 1.4 (`governor_core.engine.profile.OPEN_VISIT`), and the testkit's stand-in server serves it too. `save_checkpoint` and `load_checkpoint` are refused while a visit is open.
2. **Every call writes through a ledger handle that commits atomically.** Writes are staged and applied together when the call succeeds; an error result, a cancel or a timeout drops them, and a write after close raises. This holds for inline calls as well as jobs.
3. **One child path, by spawn, for long tools only.** Tools declare `child_tool` (killed on cancel, process group and all) or `job_tool` (a thread, whose writes are dropped and whose next progress report raises once cancelled). Which DS tools use which is 1.2's call, by record 0005's rule.
4. **The job convention moves to the kit** (`governor_mcp_kit.protocol`), adding a `cancelled` state and the result's error flag. The testkit's fake gateway and `governor_runtime.jobs` re-export it. A tool's refusal or error is a `complete` job with an error result carrying `refusal_code`; only an unexpected exception, a timeout or a kill is `failed`.
5. **Checkpoints pickle the whole ledger** to `checkpoints/<run>/phase_<i>_<phase>/visit_<v>.pkl` and return the sha256 of the bytes written; a load checks the hash before unpickling and restores all non-skipped keys at once.

## Consequences

- Fenced calls between visits fail, so any caller outside the engine's visit loop (a parity harness, the example domain) must open a visit first.
- Python threads cannot be killed, so a cancelled thread job may keep using CPU until its next progress report or its end; only child jobs stop at once.
- From Phase 2, the gateway (2.3) can reject a call whose token `sub` differs from the open visit's; the fence records `sub` for that.
- Checkpoint files are pickles, trusted only through the engine's committed hash. Finding 14 (naming within a run, deletion) stays with 1.9.
