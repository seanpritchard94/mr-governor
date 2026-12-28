# infra/corpus-web

The research domain's "outside world" (plan 8.2, [decision record 0019](../../docs/decisions/0019-research-tool-servers.md)): the stock Caddy image, pinned by digest in `infra/compose/compose.yaml`, serving the datasets volume's `research/` directory read-only over HTTPS at `https://corpus-web:8443/<corpus>/<path>`, with a certificate from the development CA. `Caddyfile` is its whole configuration: no admin API, no directory listings, and `/healthz` for the health check. Only `fetch` reaches it (the `sources` network).

It must never serve an answer key or launch options: `fetch` is shared, so anything served here is readable from every run.
