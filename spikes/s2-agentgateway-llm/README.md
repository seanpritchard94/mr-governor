# Spike S2: agentgateway's LLM listener and guardrail hooks

Throwaway research code for plan 0.2, spike S2. The decision it feeds is
[ADR 0002](../../docs/decisions/0002-spike-s2-agentgateway-llm.md); the raw
evidence is in [`results/s2-results.json`](results/s2-results.json).

It answers: is the `/v1/decisions` route there, with Jev translation? What
contracts do the guardrail webhook and the MCP guardrail hook use, and does
the hook see `tools/list`? Does the LLM listener take the phase JWT, enforce
token and USD limits per `jwt.sub`, and load its prices from a file the
compiler writes? Does the access log carry token usage? Is trace context
propagated?

No real provider is called. Every upstream is a local mock.

## What is here

| File | What it is |
| --- | --- |
| `make_config.py` | Writes `config/agentgateway.yaml` and `config/model-catalog.json` (the cost file the 2.2 compiler would write). |
| `tokens.py`, `jwks_server.py`, `mcp_http.py` | Copies of S1's key, JWKS and raw MCP client helpers, so this spike stands alone. |
| `mocks/mock_llm.py` | An OpenAI-compatible provider (fixed usage: 1000 input, 500 output tokens), TypeSafe's `/v1/systemone`, and OpenAI's `/v1/decisions`. |
| `mocks/guard_webhook.py` | guard-service's LLM guardrail webhook: pass, mask (an email in the request, a secret in the response) or reject (`BLOCK_ME`). |
| `mocks/guard_grpc.py` | The MCP guardrail hook (gRPC `ExtMcp`) and a rate limit service (Envoy RLS) that keeps a USD budget per `sub`. |
| `mocks/stub_mcp.py` | A tiny MCP server with a safe tool, a risky tool and a tool with a poisoned description. |
| `mocks/proto/` | The two gRPC contracts, vendored unmodified from agentgateway v1.8.1 (Apache 2.0). |
| `docker-compose.yaml` | agentgateway v1.8.1 (pinned by digest), the mocks, the JWKS server, an OTel collector. |
| `run_spike.py` | Brings the stack up, runs every check, writes `results/`, tears the stack down. |

## Rerun it

Needs Docker and uv. Ports 3000, 4000, 15000 and 18001 to 18003 on
127.0.0.1 must be free (stop spike S1 first: both use 3000 and 15000).

```sh
cd spikes/s2-agentgateway-llm
uv run python run_spike.py          # about 30 seconds after the first image build
uv run python run_spike.py --keep   # leave the stack up to poke at it
docker compose down -v              # after --keep
```

Each check prints a one-line verdict. `.gen/` (keys, certificates, the live
config and cost catalog, OTLP output) is regenerated on every run and is
git-ignored.

With `--keep`, each mock shows what it received at `/_seen`:
`http://127.0.0.1:18001/_seen` (provider), `:18002` (webhook) and `:18003`
(gRPC hook and rate limit service).

## Notes

- Prices are made up: $1 and $2 per million input and output tokens for the
  `standard` tier, $3 and $6 for `reasoning`. A standard call costs $0.002,
  a reasoning call $0.006.
- The USD budget ($0.010 per `sub`) lives in `guard_grpc.py`, set by
  `USD_BUDGET_MICROS` in the compose file.
- Not a workspace member: this directory has its own `pyproject.toml` and
  `uv.lock`, and the mocks have their own `requirements.txt`. It is excluded
  from the repository's ruff, mypy, pytest and import-linter runs, and is
  kept ruff-clean with the workspace's rules (see `pyproject.toml`).
