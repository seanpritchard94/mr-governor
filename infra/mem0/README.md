# infra/mem0

The [Mem0](https://github.com/mem0ai/mem0) server that memory-service writes to, for the Mem0 memory store. It runs Mem0's open-source library with a local embedder and no LLM, so it needs no provider key and no network.

## Where it fits

This is the image and compose file for the `mem0` service in the [compose stack](../compose/README.md), which includes `compose.yaml` here together with `infra/compose/mem0.override.yaml` (for the certificate). The server's code is the `server` extra of the `memory-mem0` adapter (`adapters/memory-mem0`, module `governor_memory_mem0.server`); this directory holds the `Dockerfile` and the compose service.

```mermaid
flowchart LR
  gw["agentgateway"] --> ms["memory-service<br/>(redacts, then stores)"]
  ms -->|"MemoryStore: fs"| fs[("memory volume")]
  ms -->|"MemoryStore: mem0<br/>HTTPS, mem0-store network"| mem0["mem0 :8443"]
```

memory-service is its only caller. In the stack, memory-service is migrating from the file-system store to Mem0: it writes every item to both, recalls from the file-system store (and from Mem0 while that is down), and copied its existing items to Mem0 once (`GOVERNOR_STORE` and `GOVERNOR_MIGRATE_TO` in `infra/compose/compose.yaml`). memory-service does not wait for Mem0, so memory works with Mem0 stopped.

Only memory-service joins the `mem0-store` network, which is internal, so nothing else reaches the server and it reaches nothing. The server has no authentication of its own (review queue, 4.5).

## Using it

### API (HTTPS on 8443)

- `POST /memories` and `POST /search`, in the shapes of Mem0's own REST server (only the fields in `governor_memory_mem0.wire`).
- `POST /memories/filter`: not part of Mem0's API. Memories matching a metadata filter, unscored, from Mem0's `get_all`.
- `GET /healthz`, for the image's health check.

### Settings

| Setting | Value | Why |
|---|---|---|
| `infer` | always false | Mem0 stores each item as given and calls no LLM. A request asking for inference is refused. |
| LLM | `https://no-llm.invalid/v1`, a placeholder key | Mem0 builds an LLM client when it starts. It never calls it; if it did, the call would fail rather than reach a provider. |
| Embedder | FastEmbed, local ONNX models in the image | `BAAI/bge-small-en-v1.5` for embeddings and `Qdrant/bm25` for keyword scoring, fetched at build time. `HF_HUB_OFFLINE=1` makes a missing model an error rather than a download. |
| Vector store | Qdrant's embedded mode on `/data` | Qdrant's files and Mem0's history live on the `mem0-data` volume. |
| `MEM0_TELEMETRY` | `false` | No PostHog events or remote configuration. The server refuses to start otherwise. |
| `GOVERNOR_DATA_DIR` | `/data` | The volume. |
| `GOVERNOR_EMBEDDER_MODEL`, `GOVERNOR_EMBEDDING_DIMS` | `BAAI/bge-small-en-v1.5`, `384` | Change both together, with a fresh volume: Qdrant's collection is made with the dimension. |
| `GOVERNOR_TLS__CERTFILE`, `GOVERNOR_TLS__KEYFILE` | the stack's certificate for `mem0` | Every hop is HTTPS. |

The image (`Dockerfile`, built from the repository root) installs `governor-memory-mem0[server]` from the lockfile (Mem0 2.2.1, FastEmbed and uvicorn) and runs as uid 10001.

### Running it on its own

With a certificate directory of your own (it must hold `tls.crt` and `tls.key`, for the name `mem0`):

```sh
MEM0_CERTS_DIR=/path/to/certs docker compose -p mem0-check -f infra/mem0/compose.yaml up --build -d
docker inspect --format '{{.State.Health.Status}}' mem0-check-mem0-1   # healthy
docker compose -p mem0-check -f infra/mem0/compose.yaml down -v
```

## Extension points

- **Make Mem0 the only store:** set memory-service's `GOVERNOR_STORE` to the `mem0` adapter (`{"adapter": "mem0", "options": {"base_url": "https://mem0:8443", "ca_bundle": "/certs/ca/ca.crt"}}`) and drop `GOVERNOR_MIGRATE_TO`.
- **Use another memory backend:** memory-service reaches stores only through the `MemoryStore` port (`governor.memory` entry points `fs` and `mem0`). A new backend is a sibling adapter that passes the `MemoryStore` contract suite in `governor-testkit`; it needs no change here.
- **Change the embedder:** set `GOVERNOR_EMBEDDER_MODEL` and `GOVERNOR_EMBEDDING_DIMS` together, fetch the model in the `Dockerfile`'s build step, and start from a fresh `mem0-data` volume.

## Tests

- `uv run pytest adapters/memory-mem0`: the server in process (`tests/unit/test_server.py`), the store adapter, and the `MemoryStore` contract suite.
- `make stack-up`, then `make stack-test`: the compose tests check that a memory reaches Mem0 already redacted.

## Learn more

- [Decision record 0029](../../docs/decisions/0029-mem0.md): Mem0
- [Decision record 0040](../../docs/decisions/0040-memory-service.md): memory-service
- [`services/memory-service`](../../services/memory-service/README.md)
