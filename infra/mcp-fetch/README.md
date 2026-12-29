# infra/mcp-fetch

The research domain's third-party MCP target (plan 8.2, decision records [0018](../../docs/decisions/0018-research-domain-third-party-fetch.md) and [0019](../../docs/decisions/0019-research-tool-servers.md)): the MCP project's reference [`fetch`](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch) server (`mcp-server-fetch`, MIT), unmodified, in a container of ours.

- `requirements.in` pins the server; `requirements.txt` is compiled from it with hashes (`uv pip compile requirements.in --universal --python-version 3.14 --generate-hashes -o requirements.txt`), and the image installs only that, with `--require-hashes`.
- `Caddyfile`: Caddy (the official image's binary, pinned by digest) on 8443 with the stack's certificate. It answers 401 unless `Authorization` is `Bearer <key>`, the key the gateway's `backendAuth` sends, removes the key, sets `Host: 127.0.0.1:3001` (the server's DNS-rebinding guard accepts only a loopback host) and proxies to the server.
- `entrypoint.sh` runs Caddy, with the key from `MRG_FETCH_KEY_FILE` in its environment alone, and the server (`--transport streamable-http` on `127.0.0.1:3001`, `--no-readability-js`, plus the flags in `MRG_FETCH_ARGS`), and stops the container when either exits.
- `healthcheck.py`: healthy while the server answers on loopback and Caddy accepts connections.

In compose (`infra/compose`) it runs as the service `fetch`, on two internal networks (the gateway's and `corpus-web`'s), with `--allowed-hosts corpus-web --allow-private-ips`, `SSL_CERT_FILE` set to the development CA, and the key from the `fetch-key` volume that only it and the gateway mount. The engine's launcher joins it as a shared target to the endpoint of every run whose domain calls it (the research domain's; decision record 0026), and to no other.

To update the server, change `requirements.in`, recompile `requirements.txt`, and rerun the compose tests (`make stack-test`), which call it through the gateway.
