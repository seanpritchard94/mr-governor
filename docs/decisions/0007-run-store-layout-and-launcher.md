# 0007: The run store's layout, checkpoint pruning and the Docker launcher

**Status:** Accepted (unattended, in the review queue) · **Date:** 2026-12-27 · **Subphase:** 1.9 · **Settles:** open review findings 13 (store side) and 14; open finding 1 for the pre-catalog launcher

## Context

GOVERNOR keeps run records in `results/<run>/` and one shared `checkpoints/<fingerprint>/` directory, which every run on the same data overwrites in place: one checkpoint per lifecycle position. Plan 1.9 splits the run store into three trees, each split by run, so concurrent runs never write each other's files, and has the engine commit checkpoints in an index only it writes (1.4 built the index, `checkpoints.json`). Two questions were left open: finding 14 asked whether checkpoints within a run are overwritten in place (a crash mid-write then destroys the committed copy) or written under new names (which needs a deletion rule), and finding 13 asked that a restore never bring back launch-option keys such as `_config_results_dir`. The `RunStore` port had no delete, so pruning waited for this subphase. Finding 1 noted that "approve the image just built" must not approve anything else.

## Decision

1. **Layout.** `runstore-fs` keeps `runs/<run>/` (records, engine only), `results/<run>/` (artifacts) and `checkpoints/<run>/` (checkpoints) under one root. This departs from GOVERNOR's layout, as plan 1.9 says. The ported `test_resume.py` and restart scenarios (1.8) assert this layout.
2. **Atomic writes.** Every write goes to a temporary file in the entry's directory, is flushed, renamed over the entry, and the directory is flushed (as is the parent of any directory the write creates). A reader sees the old entry or the whole new one. The store never follows a symbolic link: it opens each directory on the way to an entry relative to the one before with `O_NOFOLLOW` and acts through that directory's descriptor, so a link a tool server plants (or swaps in mid-operation) in its own run's writable trees cannot lead a read, write or delete into another run. An entry that is itself a link is never read, and deleting one removes only the link; a read opens only regular files, without blocking, so a planted FIFO is not an entry. `runs()` lists a run directory it cannot read, so the engine counts that run's index as unreadable (and prunes nothing across runs) instead of taking the run for absent. `save_checkpoint` returns the sha256 of the exact bytes it handed to the store (the kit hashes the buffer it writes), so the engine commits the hash of what is on disk.
3. **A new name per visit, then delete what the index no longer needs** (finding 14). Checkpoints are `phase_<i>_<phase>/visit_<v>.pkl`, never overwritten. After each commit the engine deletes the run's checkpoints that its new index does not reference: on a backtrack, the demoted visits' checkpoints and the previous latest one, plus any file a crash left between a save and its commit. Only names of the checkpoint form (`CHECKPOINT_NAME_PATTERN`, made by `checkpoint_name`, which the kit uses) are deleted, so another file a tool writes in the tree stays. Deletion always follows the index write, so a crash between them leaves an extra file, never an index that names a missing one.
4. **Pruning across runs.** Once, when a run ends, for each phase its final index committed with its own checkpoint, every *finished* older run (its `summary.json` is written) with the same fingerprint and goal loses its checkpoint for that phase (only a name of the checkpoint form, as within a run). Each index that references a pruned checkpoint (including a resumed run's inherited boundaries) is rewritten without it, keeping its `updated_at`, before the file is deleted. Waiting for the end means a phase committed and later demoted by a backtrack never costs the older run its copy. A checkpoint that an unfinished run's index references is never pruned, and nothing is pruned across runs when another run's index could not be read (it might name the checkpoint). The other runs' indexes are those read when the run started, which is sound while one run executes at a time (Phase 1); concurrent runs need a lease on the store first. Pruning is best effort: a store error is logged and the run goes on, and each delete stands alone, so one file that cannot go never keeps the rest. The rules are a pure function, `governor_core.engine.checkpoints.plan_prune`.
5. **`RunStore.delete`** joins the writer protocol (idempotent; a missing entry is not an error). The reader protocol is unchanged.
6. **The restore skip list** (finding 13). The engine sends the domain profile's `restore_skip_keys` with every `load_checkpoint` (1.4); a contract test in `runstore-fs` round-trips a checkpoint through the MCP kit on the file-system store and shows that a launch-option key (`_config_results_dir`) and seeded keys keep the new run's values while tool state under the same prefix comes back. The data-science list itself is the pack's (1.3, `RESTORE_SKIP_KEYS`), and the pack's contract suite runs the same round trip with it.
7. **The launcher** (`launcher-docker`) starts the run's container from the image pinned by digest (a repo digest, or for a local build the image id), refuses an image the daemon does not hold (it never pulls) or one whose repository does not match, and passes the launch options as `MRG_LAUNCH_OPTIONS` (JSON) with `MRG_RUN_ID`, `MRG_TARGET` and `MRG_RUN_STORE_ROOT`. It mounts the run store volume's `results/` and `checkpoints/` read-only, the run's own subdirectories read-write on top (volume subpaths, Docker Engine API 1.45 or later), and never `runs/`. It waits for the image's `HEALTHCHECK` (an image without one is refused), registers the target on agentgateway's per-run endpoint `/runs/<run>/mcp` through the admin API, and polls `initialize` there until it answers 200. `remove` deregisters before it stops and removes the container, and removes the container even when the gateway cannot be reached. A failure or a cancellation at any step undoes the earlier ones; after a failed or cancelled `create` the container is removed only if it carries this launch's nonce label (`dev.mr-governor.launch`), so a name that belongs to another launch is never touched.
8. **Pre-catalog image approval** (finding 1, the 1.9 part). Until 6.6, the approved digest is the engine's `images` setting, which the compose stack (1.7) sets to the image it has just built. That approves exactly that image and nothing else (there is no catalog yet to re-approve); 6.6's image-only approval mode replaces the setting.

```mermaid
sequenceDiagram
  participant E as Engine
  participant S as RunStore (runs/)
  participant T as ds-tools
  participant C as RunStore (checkpoints/)
  E->>T: save_checkpoint(phase, phase_index, visit)
  T->>C: write phase_i_phase/visit_v.pkl (temp file, fsync, rename)
  T-->>E: {name, sha256}
  E->>S: write runs/<run>/checkpoints.json (the commit)
  E->>C: delete this run's unreferenced checkpoints
  Note over E: when the run ends
  E->>S: rewrite older finished runs' indexes without pruned checkpoints
  E->>C: delete the pruned older checkpoints
```

## Consequences

- Disk use stays near GOVERNOR's: one checkpoint per committed boundary plus the latest, per run, and a finished run's checkpoints go once a newer run on the same subject ends having committed the same phases. While a run executes, the older run's copies remain, so up to twice GOVERNOR's use.
- A crashed run (no summary) keeps its checkpoints until someone removes the run; that is the price of never pruning what a resumable run may need.
- The engine container needs the Docker socket and the run store volume mounted at the launcher's `local_root` (1.7), so it can create each run's directories before mounting them as subpaths.
- Phase 1's gateway checks no tokens, so the run's endpoint has no binding policy and the readiness probe sends no token. 2.3 adds the `jwt.run_id` binding (written before the targets) and probes with a token for the run and for another run, as decision record 0001 describes.
- The per-run container's DNS name is `<target>-<run_id>` (the option `host_template`). How its TLS certificate covers that name is open for 1.7.
