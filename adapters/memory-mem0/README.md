# governor-memory-mem0

The Mem0 `MemoryStore` (architecture 6 and 7.5, plan 4.5; [decision record 0029](../../docs/decisions/0029-mem0.md)), in two parts:

- **The adapter** (`Mem0MemoryStore`, entry point `governor.memory: mem0`), which memory-service loads. It speaks the part of Mem0's REST API in `governor_memory_mem0.wire` over HTTPS. Options: `base_url` (the Mem0 server), `ca_bundle`, `timeout_seconds` (10), `threshold` (0: the nearest `k` come back). It holds no key.
- **The server** (`governor_memory_mem0.server`, the `server` extra), which the `infra/mem0` image runs: Mem0 2.2.1's library with FastEmbed as a local embedder, Qdrant's embedded mode on `/data`, no LLM and no telemetry. See [infra/mem0](../../infra/mem0/README.md).

What the adapter does at the boundary:

- **Scope.** A scope becomes Mem0's `user_id` as `scope-<sha256>`, and the scope is stored in the metadata; a hit whose scope, `user_id` or id does not match is dropped.
- **Items.** One message per item, stored with `infer` off. Kind, idempotency key, id, evidence and source hash go in the metadata (`governor_*` keys), and hits are rebuilt from them.
- **Ids** are the core's `item_id(idempotency_key)`, as in every store, so `CompositeMemoryStore` gets one id from both of its stores.
- **Idempotency.** Before a write, an unscored lookup of the item's id in its scope (`POST /memories/filter`, the server's one route that is not Mem0's); writes run one at a time.
- **Failures.** A transport error, a timeout, a non-2xx status or an unreadable reply is a `MemoryUnavailableError`. No retries.

During the migration memory-service wraps this store and the filesystem store in the core's `CompositeMemoryStore` (setting `migrate_to`; [memory-service](../../services/memory-service/README.md)).

Tests: `tests/contract/` runs the `MemoryStore` contract suite against the real server app with Mem0 in process (Qdrant on a temporary directory, a word-hashing embedder in place of FastEmbed, so no model is downloaded); `tests/unit/` covers the translation, scope checks, idempotency, failures and the loader (`test_store.py`), and what the server accepts and refuses and how it configures Mem0 (`test_server.py`).
