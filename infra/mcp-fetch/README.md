# infra/mcp-fetch

The research domain's third-party MCP server: the MCP project's reference [`fetch`](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch) server (`mcp-server-fetch`, MIT), unmodified, in a container of ours. It is also the worked example of how mr-governor runs **any** third-party MCP server: in its own container, over HTTPS, behind the gateway, with a key the gateway brokers.

## Where it fits

This is infrastructure, not a Python project. It runs as the `fetch` service in the [compose stack](../compose/README.md), as a **shared target**: one long-lived container that the engine's launcher joins to the gateway endpoint of every run whose domain calls it (today the research domain's), and to no other. Data-science runs never see it.

```mermaid
flowchart LR
  gw["agentgateway"] -->|"HTTPS + brokered key<br/>(fetch network)"| caddy
  subgraph container["fetch container"]
    caddy["Caddy on 8443<br/>checks and strips the key"] -->|"loopback :3001"| server["mcp-server-fetch"]
  end
  server -->|"HTTPS (sources network)"| web["corpus-web"]
```

- Only the gateway reaches it, on the internal `fetch` network.
- It reaches only [`corpus-web`](../corpus-web/README.md), on the internal `sources` network. Neither network has a route out.
- The research domain's catalog marks `fetch/fetch` **risky**, because it is the domain's egress tool.

## Using it

### The files

| File | What it does |
|---|---|
| `requirements.in` | Pins the server (`mcp-server-fetch==2026.12.25`). |
| `requirements.txt` | Compiled from `requirements.in` with hashes. The image installs only this, with `--require-hashes`. |
| `Dockerfile` | Python 3.14 with the server in a virtual environment, plus the Caddy binary from the official image (both pinned by digest). Runs as uid 10001. |
| `Caddyfile` | The TLS front on 8443, with the stack's `fetch` certificate. It answers 401 unless `Authorization` is `Bearer <key>`, then removes the key, sets `Host: 127.0.0.1:3001` (the server's DNS-rebinding guard accepts only a loopback host) and proxies to the server. |
| `entrypoint.sh` | Starts Caddy and the server, and stops the container when either exits. The key from `MRG_FETCH_KEY_FILE` (default `/run/mcp-fetch/key`) goes into Caddy's environment alone, never the server's, and a key shorter than 32 characters is refused. The server runs `--transport streamable-http` on `127.0.0.1:3001` with `--no-readability-js`, plus the flags in `MRG_FETCH_ARGS`. |
| `healthcheck.py` | Healthy while the server answers HTTP on loopback and Caddy accepts connections on 8443. Neither probe sends the key. |

### In the compose stack

The `fetch` service sets:

- `MRG_FETCH_ARGS: --allowed-hosts corpus-web --allow-private-ips --timeout-ms 10000`. `--allow-private-ips` is needed because Docker's addresses are private; the internal networks and the host allowlist confine it instead ([decision record 0045](../../docs/decisions/0045-research-domain-third-party-fetch.md)).
- `SSL_CERT_FILE` to the development CA, so it trusts `corpus-web`'s certificate.
- The key from the `fetch-key` volume, which `init` makes once (`openssl rand -hex 32`) and which only `init`, the gateway and `fetch` mount.

The gateway sends the key as the target's `backendAuth`, read from a file reference (`/secrets/fetch/key`), so the engine registers the target without ever holding the value. The target appears twice in the stack's configuration:

- in the engine's `GOVERNOR_LAUNCHER` setting, under `shared_targets`, so the launcher adds it to each research run's endpoint;
- under `mcp.targets` in [`infra/agentgateway/config.yaml`](../agentgateway/config.yaml), so `mrg catalog approve --live` can list its tools with the catalog token. No role holds it on that shared endpoint, so nothing calls it there.

Because it is a live third-party target, `make stack-up` approves its tools into the pinned tool catalog from the running stack, and the engine refuses a run whose `fetch` tools later differ.

## Extension points

**Update the server:** change the pin in `requirements.in`, recompile `requirements.txt`, and rerun the compose tests:

```sh
uv pip compile requirements.in --universal --python-version 3.14 --generate-hashes -o requirements.txt
```

Then re-approve the live target (`make stack-up` does it).

**Add another third-party MCP server:** copy this directory's pattern.

1. A container of its own, with the server pinned by hash and unmodified.
2. A TLS front that checks a brokered key and strips it before the server sees it. A server that speaks only stdio needs a stdio-to-HTTP bridge as its entrypoint: stdio never crosses a container boundary.
3. Internal networks only: one shared with the gateway, and one per host it may reach.
4. A key volume made by `init`, mounted only by the gateway and the server.
5. A `shared_targets` entry in the engine's launcher settings, and an `mcp.targets` entry in the gateway's configuration for live approval.
6. The tools in your domain's catalog and roles, marked risky where they reach outside.

## Tests

The compose tests (`make stack-up`, then `make stack-test`; `apps/mrg-cli/tests/compose`) call `fetch` through the gateway: they check that the gateway brokers its key, that `fetch` reads `corpus-web`, and that it reaches nothing else.

## Learn more

- Decision records [0045](../../docs/decisions/0045-research-domain-third-party-fetch.md) (choosing `fetch`), [0046](../../docs/decisions/0046-research-tool-servers.md) (the research tool servers), [0026](../../docs/decisions/0026-leak-review.md) (why only the research domain's runs get `fetch`) and [0047](../../docs/decisions/0047-risky-tool-marks.md) (risky-tool marks)
- [Reference architecture, section 7.2](../../docs/design/reference-architecture.md#72-several-mcp-servers-per-domain): several MCP servers per domain, third-party ones included, and credential brokering
