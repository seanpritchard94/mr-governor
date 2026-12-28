# governor-guard-service

The guard chains, outside the worker (architecture 7.6, plan 6.1; [decision record 0018](../../docs/decisions/0018-guard-service.md)). The worker is not a security boundary, so every guard point that screens model traffic runs here, called by agentgateway, and fails closed.

## What it serves

| Listener | Caller | What |
|----------|--------|------|
| HTTPS `POST /request` | agentgateway's LLM listener, before the model | G1 (inbound context) and G2 (LLM request) on every untrusted fragment of every turn |
| HTTPS `POST /response` | agentgateway's LLM listener, after the model | G3 (LLM response) on every choice |
| gRPC `agentgateway.dev.ext_mcp.ExtMcp` (`GOVERNOR_GRPC_PORT`, 9443) | agentgateway's MCP listener (`mcpGuardrails`, `kind: remote`) | `tools/call` requests: G2 on every string argument, G4 on risky calls. `tools/call` results: G1 on every text block and structured string |
| HTTPS `PUT /v1/provenance`, `POST /v1/provenance/release` | the engine | each visit's trusted instruction sections, by `sub` |
| HTTPS `GET /healthz` | the container's health probe | |

Both listeners serve the certificate in `GOVERNOR_TLS`. In the compose stack only the gateway and the engine share its network (`guard`, internal), so the worker can neither register provenance nor ask for a verdict.

## How a request is screened

- **Chains.** `GOVERNOR_CHAINS` maps each guard point to its links, cheap to expensive, each a `governor.guard` adapter with a `name`, `version`, optional `calibration`, `mode` (`shadow` by default) and `timeout_seconds`. The core's `GuardChain` runs them: the first enforced block wins, an enforced redaction feeds the later links, a shadow verdict is recorded and not acted on. A point with no chain refuses everything, so there is no off mode.
- **Verdict cache.** One cache for every chain, keyed by guard point, link name, version, calibration and content hash. Each item is screened once per point; recalibrating a guard retires only its verdicts; promoting a guard from shadow to enforce re-screens nothing.
- **Latency budget.** `GOVERNOR_BUDGET_SECONDS` (2 s) bounds one request across every item and chain, on top of each link's timeout. A link that has no budget left blocks.
- **Provenance.** The engine registers the texts of the visit's `INSTRUCTION` sections. They are cut out of every turn but the assistant's, wherever they appear, and the rest is split at the cuts into fragments, each its own item. Sections under 32 characters are not registered (they are screened). Labels the worker writes are never trusted.
- **Assistant turns.** The response webhook records the hash of each answer it let through, by `sub`; the request webhook skips G1 only for assistant text it recorded for the same `sub`. Anything else labelled `assistant` is screened.
- **`sub`.** From the `x-mrg-sub` header, which the gateway sets from `jwt.sub` (a failed expression removes it, so a worker cannot supply its own), and from the MCP hook's `sub` metadata. With no `sub`, nothing is trusted.

## What it answers

- Webhook: pass, or reject with HTTP 403 and `blocked by guard-service (<point>)` (the guard's reason goes in `reason`, which the gateway logs). **An enforced redaction rejects**: in agentgateway v1.8.1 a mask rebuilds the provider request from plain role and text pairs and drops tool calls, tool results and cache marks. Any failure rejects with 503, and so does a body this service cannot read (no messages or choices, or a request with no text at all), so a payload shape that drifts from v1.8.1's never passes as "nothing to screen".
- MCP hook: pass; the params or result with each redacted string replaced in place; or an `AuthorizationError` with the reason, which the client gets as a JSON-RPC error. A `tools/call` with no `risky` metadata counts as risky. Any failure refuses.

## Configuration

```sh
GOVERNOR_PORT=8443 GOVERNOR_GRPC_PORT=9443
GOVERNOR_TLS='{"certfile": "/certs/self/tls.crt", "keyfile": "/certs/self/tls.key"}'
GOVERNOR_CHAINS='{"g1": [{"name": "rules", "guard": {"adapter": "<a governor.guard adapter>"}, "mode": "shadow"}]}'
GOVERNOR_DECISIONS='{"primary": {"adapter": "decisions-api", "options": {...}}, "judge": {"adapter": "llm-judge", "options": {...}}}'
```

`GOVERNOR_DECISIONS` builds the decision fallback chain (plan 5.2), each link under its own `Monitoring` decorator (`GOVERNOR_MONITOR`), failing closed. `wiring.register_in_tree_guards` is where 6.3 registers its classifier and judge guards with that client. No guard adapter ships yet: 6.2 adds the deterministic guards and Presidio, so the compose stack configures no chain and the gateway does not call the service until 6.4.

## The ExtMcp messages

`src/governor_guard_service/_proto/` is protoc output for `proto/ext_mcp.proto` (vendored from agentgateway v1.8.1), excluded from ruff and from strict mypy (its stub is still used). The service uses a generic gRPC handler, so no servicer code is generated. Regenerate after changing the proto, from this directory:

```sh
tmp=$(mktemp -d) && mkdir -p "$tmp/governor_guard_service/_proto" \
  && cp proto/ext_mcp.proto "$tmp/governor_guard_service/_proto/" \
  && uv run python -m grpc_tools.protoc -I"$tmp" --python_out=src --pyi_out=src \
       "$tmp/governor_guard_service/_proto/ext_mcp.proto"
```

`tests/unit/test_wiring.py` fails when the checked-in module is stale.

## Tests

- `tests/unit/`: the webhook and provenance API through the app, the MCP hook (and its gRPC server over TLS), provenance, and the composition root, including the decision seam 6.3 plugs into.
- `tests/gateway/`: guard-service in this process over TLS, behind the pinned agentgateway in Docker, on both wire protocols and the MCP listener. Run with `MRG_GUARD_GATEWAY=1 uv run pytest services/guard-service/tests/gateway` (needs Docker and openssl).
