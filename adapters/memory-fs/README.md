# governor-memory-fs

The reference `MemoryStore` (architecture 6 and 7.5, plan 4.1): learned items as JSON lines in `<root>/items.jsonl`, inside memory-service. Entry point `governor.memory: fs`, option `root` (a directory that must exist; in compose, memory-service's own `memory` volume).

- **Synchronous and durable.** A write appends one line, flushes it and syncs the file before it returns. Any OS error is a `MemoryUnavailableError`, so memory-service answers with an error and the engine's outbox retries (the store queues nothing).
- **Idempotent.** An item's id is `mem-` plus a hash of its idempotency key, and a second write with the same key returns the first id without writing.
- **Crash safe.** A torn last line (a crash mid-append) is cut off when the file is next read. A bad line anywhere else is `StoreCorruptError` (a `MemoryUnavailableError`): the store refuses every call until a person repairs the file.
- **Search** ranks the scope's items by the share of the query's words each contains, newest first among equals. The contract fixes only scope, kinds and `k`; Mem0 (4.5) brings semantic search.
- One process owns the file: memory-service is its only writer.

Memory fails open (principle 5): if the root is missing, the registry falls back to the null store, which recalls nothing and refuses writes.

Tests: `tests/contract/` runs the `MemoryStore` contract suite; `tests/unit/` covers restarts, torn and corrupt lines, failed writes, an unreadable file, ranking and the loader.
