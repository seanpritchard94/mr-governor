# governor-runstore-fs

A run store on a plain directory, usually the compose stack's shared run-store volume. It keeps each run's records (audit log, summary, checkpoint index), its artifacts and its checkpoints, with atomic writes and no way for one run's files to reach another's.

## Where it fits

This is an adapter: it implements the `RunStore` port (`governor_core.ports.run_store`). It runs in the **engine** container. The engine writes each run's records through it, commits and prunes checkpoints, and reads runs back for resume and restart.

The run's tool servers do not load this adapter. They write their own run's artifacts and checkpoints straight to the same volume, which [`launcher-docker`](../launcher-docker/) mounts into their containers. That is why the layout below matters: the mounts and this adapter must agree on it. See step 8 of [follow one run through the code](../../docs/guides/codebase-tour.md#follow-one-run-through-the-code).

The root holds three trees, each split by run:

| Tree (`StoreTree`) | Directory | Who writes |
|---|---|---|
| `records` | `runs/<run>/` | The engine only: audit log, summary, denials, checkpoint index. Never mounted into a tool server. |
| `artifacts` | `results/<run>/` | The run's tool servers: deliverables, out-of-fold predictions. |
| `checkpoints` | `checkpoints/<run>/` | The run's checkpoint target (for example ds-tools). The engine commits and prunes. |

An entry's name is its path below `<tree>/<run>/`, checked by the core's `StoredRef`.

## Using it

Entry point: group `governor.run_store`, name `fs` (`governor_runstore_fs.loader:load`). One option:

| Option | Meaning |
|---|---|
| `root` | The directory that holds `runs/`, `results/` and `checkpoints/`. It must exist, or the engine does not start (the run store holds the audit record, so it fails closed). |

The engine selects it with `GOVERNOR_RUN_STORE` (the default is the in-memory store, which keeps nothing across restarts). The compose stack sets:

```
GOVERNOR_RUN_STORE='{"adapter": "fs", "options": {"root": "/runstore"}}'
```

The launcher's `run_store` option must name the same volume, with `local_root` set to this `root`.

### Guarantees

- **Atomic writes.** Bytes go to a temporary file (prefix `.mrg-tmp-`) in the same directory, which is flushed and renamed over the entry, then the directory is flushed. A crash mid-write leaves the earlier entry whole. `list` hides temporary files.
- **No symbolic links.** The store opens each directory on the way to an entry relative to the one before, with `O_NOFOLLOW`. A link planted in a tree, even one swapped in mid-operation, is refused, so no read, write or delete can leave its run. An entry that is itself a link is never read, and deleting one removes only the link.
- **Regular files only.** Reads open without blocking and accept only regular files, so a planted FIFO is not an entry.
- **Typed errors.** Every OS error is a `RunStoreError` (or `EntryNotFoundError`), and every file descriptor is closed on every path.
- **Listings never shrink silently.** A run directory that cannot be read is still listed by `runs()`, and a subdirectory that cannot be read fails `list()`. The engine then counts that run's index as unreadable and prunes nothing across runs; its resume and restart selection skip the run with a warning, so one damaged run never stops later ones.

Which runs a process may write is enforced by its container's mounts, not by this adapter.

## Extension points

It implements `RunStore` (`read`, `list`, `runs`, `write`, `delete`) and passes `RunStoreContract` from `governor_testkit.contracts.run_store`.

To keep runs in object storage or a database, write a sibling adapter (for example `adapters/runstore-s3`) that passes the contract suite and publishes a loader under `governor.run_store`. Two things to keep in mind:

- Today's tool servers write artifacts and checkpoints to a mounted directory, so a store that is not a filesystem also needs a way for them to write (and a launcher that gives them access to their own run only).
- Keep the same promises: atomic writes, nothing that lets one run's entry name another run's files, and listings that fail rather than drop an unreadable run.

## Tests

```
uv run pytest adapters/runstore-fs
```

- `tests/contract/` runs `RunStoreContract`, and a checkpoint round trip through the MCP kit that shows a restore never brings back the new run's configuration keys.
- `tests/unit/` covers atomic writes, symbolic links (including one swapped in after listing), FIFOs, descriptor leaks, unreadable run directories, OS error mapping and the loader.

## Learn more

- [Decision record 0007](../../docs/decisions/0007-run-store-layout-and-launcher.md): the run store layout and the launcher.
- [`launcher-docker`](../launcher-docker/): the mounts that decide which runs a tool server may write.
