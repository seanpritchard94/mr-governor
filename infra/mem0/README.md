# infra/mem0

The Mem0 server memory-service writes to during the migration to Mem0 (plan 4.5; [decision record 0029](../../docs/decisions/0029-mem0.md)).

- `Dockerfile`: installs `governor-memory-mem0[server]` from the lockfile (Mem0 2.2.1, FastEmbed, uvicorn) and fetches FastEmbed's `BAAI/bge-small-en-v1.5` and `Qdrant/bm25` models at build time. It runs as uid 10001 and probes `/healthz`.
- `compose.yaml`: the `mem0` service, its `mem0-data` volume (Qdrant's files and Mem0's history) and the internal `mem0-store` network. infra/compose includes it, with `infra/compose/mem0.override.yaml` for the certificate.

The server serves HTTPS on 8443: `POST /memories` and `POST /search` in the shapes of Mem0's own REST server (only the fields in `governor_memory_mem0.wire`), `POST /memories/filter` (not Mem0's: memories matching a metadata filter, unscored, from Mem0's `get_all`), and `GET /healthz`.

| Setting | Value | Why |
|---|---|---|
| `infer` | always false | Mem0 stores each item as given and calls no LLM. A request asking for inference is refused. |
| LLM | `https://no-llm.invalid/v1`, a placeholder key | Mem0 builds an LLM client when it starts. It never calls it; if it did, the call would fail, not reach a provider. |
| Embedder | FastEmbed, local ONNX models in the image | No provider key, no network. `HF_HUB_OFFLINE=1`. |
| `MEM0_TELEMETRY` | `false` | No PostHog events or remote notice configuration. The server refuses to start otherwise. |
| `GOVERNOR_DATA_DIR` | `/data` | The volume. |
| `GOVERNOR_EMBEDDER_MODEL`, `GOVERNOR_EMBEDDING_DIMS` | `BAAI/bge-small-en-v1.5`, 384 | Change both together, with a fresh volume: Qdrant's collection is made with the dimension. |
| `GOVERNOR_TLS__CERTFILE`, `GOVERNOR_TLS__KEYFILE` | the stack's certificate for `mem0` | Every hop is HTTPS. |

In the stack only memory-service joins `mem0-store`, and the network is internal, so nothing else reaches the server and it reaches nothing. It has no authentication of its own (review queue, 4.5). memory-service does not wait for it: memory works with Mem0 stopped.

Check it on its own, with a certificate directory of your own:

```
MEM0_CERTS_DIR=/path/to/certs docker compose -p mem0-check -f infra/mem0/compose.yaml up --build -d
docker inspect --format '{{.State.Health.Status}}' mem0-check-mem0-1   # healthy
docker compose -p mem0-check -f infra/mem0/compose.yaml down -v
```
