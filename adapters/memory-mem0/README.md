# governor-memory-mem0

A memory store backed by [Mem0](https://github.com/mem0ai/mem0), self-hosted and open source, for semantic recall instead of word matching. The package has two parts: the adapter memory-service loads, and the small Mem0 server that the `infra/mem0` image runs.

## Where it fits

- **The adapter** (`Mem0MemoryStore`) implements the `MemoryStore` port (`governor_core.ports.memory`). It runs inside the **memory-service** container and calls the Mem0 server over HTTPS. It holds no key: the server calls no model provider.
- **The server** (`governor_memory_mem0.server`, installed with the `server` extra) runs in its own **mem0** container: Mem0 2.2.1's library with FastEmbed as a local embedder and Qdrant's embedded mode on `/data`, with no LLM and no telemetry. In the stack only memory-service can reach it, on an internal network. See [`infra/mem0`](../../infra/mem0/README.md).

```mermaid
flowchart LR
  MS["memory-service<br/>(Mem0MemoryStore)"] -- "HTTPS" --> M0["mem0 container<br/>(governor_memory_mem0.server)"]
  M0 --> Q["Qdrant + FastEmbed<br/>on /data"]
```

memory-service redacts personal data from every write and screens it (and triages it, when triage is on) before it reaches a store. See [architecture section 7.5](../../docs/design/reference-architecture.md#75-memory-an-mcp-service-that-the-agent-and-the-engine-both-use) and [`services/memory-service`](../../services/memory-service/).

## Using it

### The adapter

Entry point: group `governor.memory`, name `mem0` (`governor_memory_mem0.loader:load`).

| Option | Default | Meaning |
|---|---|---|
| `base_url` | required | The Mem0 server, over HTTPS. |
| `ca_bundle` | system store | The CA bundle that verifies the server. |
| `timeout_seconds` | `10` | Each request's deadline. The first search after the server starts loads its models. |
| `threshold` | `0` | The weakest score a recalled hit may have. `0` returns the nearest `k`, as the filesystem store does. |

The loader does not call Mem0, so a Mem0 that is down at start costs only the calls made while it is down. Each becomes an error the engine's outbox retries.

memory-service can use it as its only store (`GOVERNOR_STORE`) or as the store it migrates to. The compose stack does the second: [`memory-fs`](../memory-fs/) stays the primary store and every write also goes to Mem0, with the existing items copied over once:

```
GOVERNOR_STORE='{"adapter": "fs", "options": {"root": "/memory"}}'
GOVERNOR_MIGRATE_TO='{"store": {"adapter": "mem0", "options": {"base_url": "https://mem0:8443", "ca_bundle": "/certs/ca/ca.crt"}}}'
```

`GOVERNOR_MIGRATE_TO` also takes `read_from` (which store recall reads first) and `copy_retry_seconds`; see memory-service's settings.

What the adapter does at the boundary:

- **Scope.** A memory scope becomes Mem0's `user_id` as `scope-<sha256 of the scope>`, because Mem0 trims entity ids and refuses whitespace. The scope itself is stored in the metadata, and a hit whose stored scope, `user_id` or id does not match is dropped, so no answer can carry another scope's memory.
- **Items.** One message per item, stored with `infer` off, so Mem0 keeps the text as given and calls no LLM. The kind, idempotency key, id, evidence and source hash go in the metadata (`governor_*` keys), and hits are rebuilt from them. A hit without them is dropped.
- **Ids.** The core's `item_id(idempotency_key)`, as in every store, so `CompositeMemoryStore` gets one id from both of its stores.
- **Idempotency.** Mem0 has none, so before each write the adapter looks the item's id up in its scope (`POST /memories/filter`, the server's one route that is not Mem0's) and writes only if it is missing. Writes run one at a time.
- **Search.** Mem0's hybrid search in the scope, with `kinds` as a metadata filter and at most `k` hits. A blank query recalls nothing.
- **Failures.** A transport error, a timeout, a non-2xx status or an unreadable reply is a `MemoryUnavailableError` (a transport error or timeout is its subtype `MemoryStoreDownError`, so a migration's copy pass stops early). No retries.

### The server

`python -m governor_memory_mem0.server` (the image's command) serves HTTPS on port 8443: `POST /memories` and `POST /search` in the shapes of Mem0's own REST server (only the fields in `governor_memory_mem0.wire`), `POST /memories/filter`, and `GET /healthz`. Its settings (`Mem0ServerSettings`, `GOVERNOR_` variables):

| Setting | Default | Meaning |
|---|---|---|
| `GOVERNOR_DATA_DIR` | `/data` | Qdrant's files and Mem0's history. |
| `GOVERNOR_COLLECTION` | `governor` | The Qdrant collection. |
| `GOVERNOR_EMBEDDER_MODEL` | `BAAI/bge-small-en-v1.5` | The FastEmbed model. |
| `GOVERNOR_EMBEDDING_DIMS` | `384` | Must match the model. Change both together, with a fresh volume. |
| `GOVERNOR_TLS__CERTFILE`, `GOVERNOR_TLS__KEYFILE` | none | Serve HTTPS. Without them the server serves plain HTTP, for tests only. |
| `GOVERNOR_HOST`, `GOVERNOR_PORT` | `0.0.0.0`, `8443` | Where it listens. |

The server has no authentication of its own; the network keeps everything but memory-service away from it. See the [`infra/mem0` README](../../infra/mem0/README.md) for the image, telemetry settings and a standalone check.

## Extension points

The adapter implements `MemoryStore` and passes `MemoryStoreContract` from `governor_testkit.contracts.memory`. It does not implement `MemoryExport`, so it can be a migration's target but not its source.

To use a different memory backend (another vector store, a hosted service), write a sibling adapter that passes `MemoryStoreContract` and publishes a loader under `governor.memory`. The rules this adapter follows are the ones to keep: return the core's `item_id` as the id, make writes idempotent even if the backend is not, never return another scope's item, map every failure to `MemoryUnavailableError`, and do not retry. If the backend needs a server of its own, ship it as its own container behind HTTPS, as `infra/mem0` does.

Mem0 is pinned at 2.2.1: the server reaches into Mem0's factories, and the REST shapes are that version's ([decision record 0029](../../docs/decisions/0029-mem0.md)).

## Tests

```
uv run pytest adapters/memory-mem0
```

- `tests/contract/` runs `MemoryStoreContract` against the real server app with Mem0 in process (Qdrant on a temporary directory, and a word-hashing embedder in place of FastEmbed, so no model is downloaded).
- `tests/unit/test_store.py` covers translation, scope checks, idempotency, failures and the loader.
- `tests/unit/test_server.py` covers what the server accepts and refuses and how it configures Mem0.

## Learn more

- [Decision record 0029](../../docs/decisions/0029-mem0.md): Mem0.
- [Decision record 0040](../../docs/decisions/0040-memory-service.md): memory-service.
- [`memory-fs`](../memory-fs/): the reference store.
