# governor-runstore-fs

The `RunStore` port (architecture 7.1, "Files"; plan 1.9) on a directory, usually the compose stack's shared run-store volume. Entry point `governor.run_store: fs`, option `root`.

The root holds three trees, each split by run:

| Tree | Directory | Who writes |
|------|-----------|------------|
| `records` | `runs/<run>/` | the engine only: audit log, summary, denials, checkpoint index |
| `artifacts` | `results/<run>/` | the run's tool servers: out-of-fold predictions, deliverables |
| `checkpoints` | `checkpoints/<run>/` | the run's checkpoint target (ds-tools); the engine commits and prunes |

Writes go to a temporary file that is flushed and renamed over the entry, so a crash mid-write leaves the earlier entry whole. The store never follows a symbolic link: it opens each directory on the way to an entry with `O_NOFOLLOW`, relative to the one before, so a link planted in a tree (even one swapped in mid-operation) is refused and no entry can leave its run. An entry that is itself a link is never read, and deleting one removes only the link. Reads open only regular files, without blocking, so a planted FIFO is not an entry. A directory a write creates is flushed into its parent. Every OS error is a `RunStoreError`, and `runs()` and `list()` never shrink silently: a run directory that cannot be read is still listed, and a subdirectory that cannot be read fails the listing. The engine then counts that run's index as unreadable and prunes nothing across runs (its resume and restart selection skip the run, with a warning, so one damaged run never stops later runs). Which runs a process may write is enforced by its container's mounts, which `launcher-docker` sets up, not by this adapter.

Tests: `tests/contract/` runs the `RunStore` contract suite, and a checkpoint round trip through the MCP kit that shows a restore never brings back the new run's configuration keys. `tests/unit/` covers atomic writes, symbolic links (including one swapped in after listing), FIFOs, descriptor leaks, unreadable run directories, OS error mapping and the loader.
