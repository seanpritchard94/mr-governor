# infra/corpus-web

The research domain's stand-in for "the outside world": a small static web site that serves the research corpora over HTTPS, so the third-party [`fetch`](../mcp-fetch/README.md) tool has something real to fetch without the stack touching the internet.

## Where it fits

This is infrastructure, not a Python project: the stock Caddy image (`caddy:2.11.9-alpine`, pinned by digest in `infra/compose/compose.yaml`) with the `Caddyfile` in this directory as its whole configuration. It runs as the `corpus-web` service in the [compose stack](../compose/README.md).

```mermaid
flowchart LR
  agent["agent-worker"] -->|"fetch/fetch, through the gateway"| gw["agentgateway"]
  gw --> fetch["fetch"]
  fetch -->|"HTTPS, sources network"| web["corpus-web"]
```

Only `fetch` reaches it: both sit on the internal `sources` network, and nothing else joins it. The research domain's `library` tool server reads the same documents from the datasets volume and gives each one a URL on this site (`MRG_CORPUS_BASE_URL`, default `https://corpus-web:8443`), so the agent can fetch a document by the URL the library lists.

## Using it

It serves the datasets volume's `research/` directory, mounted read-only at `/srv/research`, at:

```
https://corpus-web:8443/<corpus>/<path>
```

For example, `https://corpus-web:8443/harbour-town/council-minutes-2019-03.md`. The corpora themselves live in `infra/compose/datasets/research/`, which `init` copies into the datasets volume on every `up`.

The configuration:

- HTTPS on 8443 with the stack's `corpus-web` certificate from [`infra/certs`](../certs/README.md).
- No admin API, no automatic HTTPS, no saved configuration.
- No directory listings: a run reads what the corpus's manifest names.
- `/healthz` answers 200, for the container's health check.

**It must never serve an answer key or launch options.** `fetch` is shared by every research run, so anything served here is readable from every run. That is why the mount is the corpora directory alone, and why a corpus's key points live in each run's launch options instead.

## Extension points

- **Add a corpus:** add a directory with its documents and a `manifest.json` under `infra/compose/datasets/research/`, following `harbour-town`. It is served here on the next `up`.
- **Point research runs at a different site:** change `--allowed-hosts` in the `fetch` service's `MRG_FETCH_ARGS` and the library's `MRG_CORPUS_BASE_URL`. A host outside the stack also needs a network with a route out for `fetch`, which deliberately has none today.

## Tests

The compose tests (`make stack-up`, then `make stack-test`; `apps/mrg-cli/tests/compose`) call `fetch` through the gateway and check that it reads `corpus-web` and nothing else.

## Learn more

- [Decision record 0046](../../docs/decisions/0046-research-tool-servers.md): the research domain's tool servers
- [Research domain spec](../../docs/design/research-domain.md)
