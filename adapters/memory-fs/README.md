# governor-memory-fs

The reference memory store: learned items kept as JSON lines in one file, `<root>/items.jsonl`. It is simple, durable and needs nothing else running, which makes it the default store in the compose stack and the baseline any other memory store is compared against.

## Where it fits

This is an adapter: it implements the `MemoryStore` port (`governor_core.ports.memory`), and also `MemoryExport`, so its items can be copied into another store during a migration. It runs inside the **memory-service** container, the only process that reads or writes the file.

memory-service exposes two MCP tools, `recall_memory` and `remember`, through the gateway. It redacts personal data from each write and screens it (and triages it, when triage is on), and only then calls this store's `add`. Searches come from the agent's `recall_memory` calls and from the engine priming each phase. See [architecture section 7.5](../../docs/design/reference-architecture.md#75-memory-an-mcp-service-that-the-agent-and-the-engine-both-use) and [`services/memory-service`](../../services/memory-service/).

## Using it

Entry point: group `governor.memory`, name `fs` (`governor_memory_fs.loader:load`). One option:

| Option | Meaning |
|---|---|
| `root` | The directory that holds `items.jsonl`. It must exist. In compose it is memory-service's own `memory` volume. |

memory-service selects its store with `GOVERNOR_STORE`. The compose stack sets:

```
GOVERNOR_STORE='{"adapter": "fs", "options": {"root": "/memory"}}'
```

Memory fails open: if the root is missing, the registry falls back to the null store, which recalls nothing and refuses writes. A refused write is kept in the engine's outbox and retried, so a memory outage costs recall, not the run.

Each line of the file is one record: `{"id": "mem-...", "stored_at": "...", "item": {...}}`. Behavior:

- **Synchronous and durable.** A write appends one line, flushes it and syncs the file before it returns. Any OS error is a `MemoryUnavailableError`, so memory-service answers with an error and the engine's outbox retries. The store itself queues nothing.
- **Idempotent.** An item's id is the core's `item_id` of its idempotency key (`mem-` plus a hash), the same id every store gives it. A second write with the same key returns the first id without writing.
- **Crash safe.** A torn last line (a crash mid-append) is cut off when the file is next read. A bad line anywhere else is `StoreCorruptError` (a `MemoryUnavailableError`): the store refuses every call until a person repairs the file, rather than guessing which items it holds.
- **Search** ranks the scope's items by the share of the query's words each one contains, newest first among equals. It is word overlap, not semantic search; use [`memory-mem0`](../memory-mem0/) for that.
- **Export** returns every item, oldest first, for a one-time copy into another store.

One process owns the file. Do not point two services at the same root.

## Extension points

It implements `MemoryStore` (`add`, `search`) and `MemoryExport` (`export`), and passes `MemoryStoreContract` and `MemoryExportContract` from `governor_testkit.contracts.memory`.

To use another memory backend, write a sibling adapter (as [`memory-mem0`](../memory-mem0/) does) that:

- stores synchronously and returns the core's `item_id(idempotency_key)` as the id, so a second write with the same key is a no-op and two stores agree on ids;
- never returns another scope's item;
- turns every backend failure into `MemoryUnavailableError` and does not retry (the outbox is the only retry loop);
- passes `MemoryStoreContract` (and `MemoryExportContract` if it can export), and publishes a loader under `governor.memory`.

To move from one store to another without downtime, set memory-service's `GOVERNOR_MIGRATE_TO`: the core's `CompositeMemoryStore` writes to both stores and copies the old store's items over once, using `export`.

## Tests

```
uv run pytest adapters/memory-fs
```

- `tests/contract/` runs `MemoryStoreContract` and `MemoryExportContract`.
- `tests/unit/` covers restarts, torn and corrupt lines, failed writes, an unreadable file, ranking and the loader.

## Learn more

- [Decision record 0040](../../docs/decisions/0040-memory-service.md): memory-service.
- [Decision record 0029](../../docs/decisions/0029-mem0.md): the move to Mem0.
- [`memory-mem0`](../memory-mem0/): the semantic-search store.
