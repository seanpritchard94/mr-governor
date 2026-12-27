# governor-runstore-fs

The `RunStore` port (architecture 7.1, "Files"; plan 1.9) on a directory, usually the compose stack's shared run-store volume. Entry point `governor.run_store: fs`, option `root`.

The root holds three trees, each split by run:

| Tree | Directory | Who writes |
|------|-----------|------------|
| `records` | `runs/<run>/` | the engine only: audit log, summary, denials, checkpoint index |
| `artifacts` | `results/<run>/` | the run's tool servers: out-of-fold predictions, deliverables |
| `checkpoints` | `checkpoints/<run>/` | the run's checkpoint target (ds-tools); the engine commits and prunes |

Writes go to a temporary file that is flushed and renamed over the entry, so a crash mid-write leaves the earlier entry whole. A name that resolves outside its run's directory (through a planted symbolic link) is refused. Which runs a process may write is enforced by its container's mounts, which `launcher-docker` sets up, not by this adapter.

Tests: `tests/contract/` runs the `RunStore` contract suite, and a checkpoint round trip through the MCP kit that shows a restore never brings back the new run's configuration keys. `tests/unit/` covers atomic writes, symbolic links and the loader.
