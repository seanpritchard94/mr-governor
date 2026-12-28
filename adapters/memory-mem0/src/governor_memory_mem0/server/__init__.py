"""The Mem0 server of infra/mem0 (plan 4.5): Mem0's own library behind the part of
its REST API that the adapter uses (:mod:`governor_memory_mem0.wire`).

Mem0's published server needs Postgres, its own user database and an OpenAI
key for its default embedder. This one keeps what memory-service needs:

- **No LLM.** Writes are stored with ``infer`` off, so Mem0 never extracts
  or merges facts with a model, and a request asking for inference is
  refused. Mem0 still builds an LLM client when it starts; it is pointed at
  an address that does not resolve, with a placeholder in place of a key,
  so a call that should never happen fails instead of reaching a provider.
- **A local embedder.** FastEmbed (ONNX), with its models baked into the
  image, so the server needs no network and no provider key.
- **Qdrant on a volume**, in Qdrant's local (embedded) mode, and Mem0's
  history in SQLite beside it: one container, no database server.
- **No telemetry.** The server refuses to start unless Mem0's telemetry is
  off (``MEM0_TELEMETRY=false``, set in the image), which also turns off
  Mem0's notices and the remote notice configuration they fetch.

It serves HTTPS on one port, for memory-service alone (the compose network
admits no one else), and answers ``/healthz`` for its probe.
"""
