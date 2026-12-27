# Spike S1: agentgateway as the MCP gateway

Throwaway research code for plan 0.2, spike S1. The decision it feeds is
[ADR 0001](../../docs/decisions/0001-spike-s1-agentgateway-mcp.md); the raw
evidence is in [`results/`](results/).

It answers: can agentgateway check engine-minted JWTs against a remote JWKS,
enforce the lifecycle's roles in CEL (custom claims, tool target and name, a
deny overlay, list-but-not-call), route a worker to its own run's MCP server,
budget tool calls per phase visit, and log every call with its claims?

## What is here

| File | What it is |
| --- | --- |
| `lifecycle.yaml` | A toy lifecycle: two targets (`ds-tools` per run, `memory` shared) and four roles. |
| `compile_policy.py` | A preview of the 2.2 policy compiler. Writes `config/agentgateway.yaml` and the two rejected routing designs in `config/variants/`. |
| `tokens.py` | Generates an RSA signing key, a rogue key, the JWKS and a throwaway TLS CA; mints role tokens. |
| `jwks_server.py` | Serves the JWKS over HTTPS (stands in for the engine's JWKS endpoint). |
| `stub/` | A tiny MCP server (Python MCP SDK 2.4.1, streamable HTTP). Each tool echoes which server answered and whether a bearer token reached it. |
| `mcp_http.py` | A raw JSON-RPC client, so the results show exactly what is on the wire. |
| `docker-compose.yaml` | agentgateway v1.8.1 (pinned by digest), the JWKS server, three stub servers, an OTel collector. |
| `run_spike.py` | Brings the stack up, runs every check, writes `results/`, tears the stack down. |

## Rerun it

Needs Docker and uv. Ports 3000 and 15000 on 127.0.0.1 must be free.

```sh
cd spikes/s1-agentgateway-mcp
uv run python run_spike.py          # about 40 seconds
uv run python run_spike.py --keep   # leave the stack up to poke at it
docker compose down -v              # after --keep
```

`run_spike.py` regenerates everything under `.gen/` (keys, certificates, the
live gateway config, OTLP output; git-ignored) and overwrites
`results/s1-results.json` and `results/access-log-sample.jsonl`. Each check
prints a one-line verdict.

With `--keep`, mint a token and call the gateway by hand:

```sh
uv run python -c 'import tokens, pathlib; print(tokens.mint(pathlib.Path(".gen"), role="ds.cleaning", run_id="run-a"))'
```

## Notes for rerunning

- The gateway writes a generated `config.session.key` into its config file on
  first start, so it runs from a writable copy in `.gen/gateway/`, never from
  `config/`. In production set `SESSION_KEY` as well, but keep the file
  writable: every admin API registration writes it.
- The admin API (port 15000) has no authentication. The compose file binds it
  to 127.0.0.1.
- agentgateway trusts the system roots for the JWKS fetch; the compose file
  points `SSL_CERT_FILE` at the spike's dev CA.
- Not a workspace member: this directory has its own `pyproject.toml` and
  `uv.lock`, and is excluded from the repository's ruff, mypy, pytest and
  import-linter runs. It is kept ruff-clean with the workspace's rules (see
  `pyproject.toml`).
- Spike S2 uses ports 3000 and 15000 too, so run the spikes one at a time.
