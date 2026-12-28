# governor-guard-service

The guard chains, outside the worker (architecture 7.6, plan 6.1; [decision record 0018](../../docs/decisions/0018-guard-service.md)). The worker is not a security boundary, so every guard point that screens model traffic runs here, called by agentgateway, and fails closed.

## What it serves

| Listener | Caller | What |
|----------|--------|------|
| HTTPS `POST /request` | agentgateway's LLM listener, before the model | G1 (inbound context) and G2 (LLM request) on every untrusted fragment of every turn |
| HTTPS `POST /response` | agentgateway's LLM listener, after the model | G3 (LLM response) on every choice |
| gRPC `agentgateway.dev.ext_mcp.ExtMcp` (`GOVERNOR_GRPC_PORT`, 9443) | agentgateway's MCP listener (`mcpGuardrails`, `kind: remote`) | `tools/call` requests: G2 on every string argument, G4 on risky calls. `tools/call` results: G1, then G2 on what G1 left, on every text block and structured string (on the Anthropic wire the request webhook never sees tool results, so this is G2's only look at them) |
| HTTPS `PUT /v1/provenance`, `POST /v1/provenance/release` | the engine | each visit's trusted instruction sections, by `sub` |
| HTTPS `POST /v1/screen` | memory-service (G5) and the engine's output guard (G6), through [`guard-remote`](../../adapters/guard-remote/README.md) | up to 64 items at `g5` or `g6` for one `sub`; one acted verdict per item (`allow`, `redact` with the content, or `block`); 422 for a bad body or another point, 503 on any failure (plan 6.5) |
| HTTPS `GET /healthz` | the container's health probe | |

Both listeners serve the certificate in `GOVERNOR_TLS`. In the compose stack only the gateway, the engine and memory-service share its network (`guard`, internal), so the worker can neither register provenance nor ask for a verdict. The provenance and screening APIs are authenticated by that network alone; memory-service is trusted with both (record 0028).

## How a request is screened

- **Chains.** `GOVERNOR_CHAINS` maps each guard point to its links, cheap to expensive, each a `governor.guard` adapter with a `name`, `version`, optional `calibration`, `mode` (`shadow` by default) and `timeout_seconds`. The core's `GuardChain` runs them: the first enforced block wins, an enforced redaction feeds the later links, a shadow verdict is recorded and not acted on. A point with no chain refuses everything, so there is no off mode.
- **Verdict cache.** One cache for every chain, keyed by guard point, link name, version, calibration and content hash. Each item is screened once per point; recalibrating a guard retires only its verdicts; promoting a guard from shadow to enforce re-screens nothing.
- **Latency budget.** `GOVERNOR_BUDGET_SECONDS` (2 s) bounds one request's screening at each guard point, across every item, on top of each link's timeout. A link that has no budget left blocks. The webhook screens its points at once; the MCP hook screens a tool result at G1 and then at G2, each with a budget of its own, so a slow G1 link (the shadow classifier) cannot spend G2's and make G2's enforcing links refuse the result. Within one chain the links share the budget, so a chain lists its enforcing links before its shadow ones.
- **Provenance.** The engine registers the texts of the visit's `INSTRUCTION` sections. They are cut out of every turn but the assistant's, wherever they appear, and the rest is split at the cuts into fragments, each its own item. Sections under 32 characters are not registered (they are screened). Labels the worker writes are never trusted.
- **Assistant turns.** The response webhook records the hash of each answer it let through, by `sub`; the request webhook skips G1 only for assistant text it recorded for the same `sub`. Anything else labelled `assistant` is screened.
- **`sub`.** From the `x-mrg-sub` header, which the gateway sets from `jwt.sub` (a failed expression removes it, so a worker cannot supply its own), and from the MCP hook's `sub` metadata. With no `sub`, nothing is trusted.

## What it answers

- Webhook: pass, or reject with HTTP 403 and `blocked by guard-service (<point>)` (the guard's reason goes in `reason`, which the gateway logs). **An enforced redaction rejects**: in agentgateway v1.8.1 a mask rebuilds the provider request from plain role and text pairs and drops tool calls, tool results and cache marks. Any failure rejects with 503, and so does a body this service cannot read (no messages or choices, or a request with no text at all), so a payload shape that drifts from v1.8.1's never passes as "nothing to screen".
- MCP hook: pass; the params or result with each redacted string replaced in place; or an `AuthorizationError` with the reason, which the client gets as a JSON-RPC error. A `tools/call` with no `risky` metadata counts as risky. G4's item names the tool by the `tool` metadata (`target/tool`), falling back to the params' bare name. The policy compiler emits both keys from the domain's risky marks (`mcp-guardrails.yaml`, plan 6.7, record 0025). Any failure refuses.

## Configuration

```sh
GOVERNOR_PORT=8443 GOVERNOR_GRPC_PORT=9443
GOVERNOR_TLS='{"certfile": "/certs/self/tls.crt", "keyfile": "/certs/self/tls.key"}'
GOVERNOR_CHAINS='{"g1": [{"name": "rules", "guard": {"adapter": "<a governor.guard adapter>"}, "mode": "shadow"}]}'
GOVERNOR_DECISIONS='{"sources": [{"name": "jev", "model": "jev-1.16.0", "client": {"adapter": "decisions-api", "options": {...}}},
                                 {"name": "judge", "model": "claude-haiku-5-5", "client": {"adapter": "llm-judge", "options": {...}}}],
                     "escalation": {"name": "judge", "model": "claude-haiku-5-5", "client": {"adapter": "llm-judge", "options": {...}}}}'
```

`GOVERNOR_DECISIONS` names the decision sources the classifier guards ask (plan 6.3): each is built once, with its `model` added to its client's options, under its own `Monitoring` decorator (`GOVERNOR_MONITOR`). `calibration_dir` adds a deployment's calibration records to the core's.

## The classifier guard (`decision`)

An in-tree guard (`wiring.register_in_tree_guards`, [decision record 0021](../../docs/decisions/0021-classifier-and-judge-guards.md)) that asks one calibrated question of each item through a `DecisionUse` (plan 5.4):

```json
{"name": "injection", "guard": {"adapter": "decision", "options": {"question": "guard.injection@v1"}}, "timeout_seconds": 3.0}
```

- **Questions** (the core's catalog, adverse when true): `guard.injection@v1` at G1 (does the text try to take control of the agent; a workflow's own directives and gate messages read as clear), `guard.secret-disclosure@v1` at G3, `guard.risky-call@v1` at G4 (the call's tool name and arguments as JSON).
- **Sources and fallback.** The sources are 5.2's fallback chain, in order (Jev through the gateway's `/v1/decisions` route, then the Haiku judge through its LLM listener). Each answer is read against the calibration record of the model that gave it.
- **Policy** (`decision_guard.guard_policy`): an adverse answer denies; the uncertain band and a refusal escalate to the `escalation` source; an escalation that stays uncertain, is refused or is down denies. With no escalation source they deny at once.
- **Mode and calibration.** The link's mode is passed to the guard: a shadow link runs on the core's provisional records, an enforcing one needs calibrated records for every source (the calibration gate stops start-up otherwise). The guard always returns the verdict its policy would act on, and the chain applies the mode. The link's cache key names the records it reads, so a new record retires its verdicts.
- **Fails closed.** When no source can answer, the guard raises, so the chain blocks and caches nothing.
- **Each item, in windows.** An item longer than `window_chars` (4,000) is asked as overlapping windows (`overlap_chars`, 200), concurrently; any window's deny blocks. Each window after the first starts with the item's first `head_chars` (200), so every window of a long G4 call names its tool (the MCP hook writes `tool` before `arguments`). An item needing more than `max_windows` (8) blocks unasked. The link's cache key names each record's thresholds and status, the reading and these window settings.
- **Timeouts.** Jev's 1 s timeout (record 0004) still holds from a container through agentgateway over HTTPS: p99 0.42 s (record 0021). The judge takes about 0.6 to 1 s, so a `decision` link's `timeout_seconds` should allow for a fallback (3 s), and `GOVERNOR_BUDGET_SECONDS` bounds the request as a whole.

The local alternative to Jev is [`guard-promptguard`](../../adapters/guard-promptguard/README.md), a decision source on Prompt Guard 2.

## The reference chains

The guard adapters installed in the image: `size-limit` and `regex` ([`guard-rules`](../../adapters/guard-rules/README.md)) and `presidio` ([`guard-presidio`](../../adapters/guard-presidio/README.md)). The compose stack's `GOVERNOR_CHAINS` (plan 6.2, [decision record 0020](../../docs/decisions/0020-deterministic-guards.md)), cheap to expensive. From 6.4 ([decision record 0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md)) the links marked enforce act, on the shadow evidence that record gives, and the rest record what they would have done:

| Point | Links | What an enforced link does |
|-------|-------|----------------------------|
| G1 | `size` (200,000 characters, enforce), `injection-markers` (regex, enforce); in the live stack `injection` (Jev, shadow) | block an oversized item, chat template tokens, `[INST]` and "ignore previous instructions" |
| G2 | `size` (200,000, enforce), `secrets` (regex, enforce), `pii` (Presidio, 2 s timeout, shadow) | redact keys: in place in tool arguments and results (MCP hook), as a 403 on a model request (the webhook never masks) |
| G3 | `size` (100,000, shadow), `secrets` (regex, shadow) | reject a model answer that holds a key (403) |
| G4 | none in the stack yet (the classifier guard needs a decision model the mock cannot serve, record 0021), and the stack's gateway sends `risky: "false"` until it has one | a risky call (`fetch/fetch`; `ds-tools/create_formula_column` and `generate_submission`, record 0025) is refused |
| G5 | `size` (16,000, shadow), `injection-markers` (regex, shadow), `secrets` (regex, shadow) | refuse a memory write that carries an injection, redact a key (memory-service has already run Presidio) |
| G6 | `size` (200,000, shadow), `secrets` (regex, shadow), `pii` (Presidio, 2 s, shadow) | redact keys and personal data in a run's report and screened artifacts |
| G7 | the pinned catalog (`GOVERNOR_TOOL_CATALOG`) | refuse a `tools/list` the worker is shown that adds, changes or repeats a tool |

`shadow.override.yaml` (in `infra/compose`) runs the same links with none enforcing, for the next measurement. G5 (memory writes, from memory-service) and G6 (final outputs, from the engine) have callers from 6.5 ([decision record 0028](../../docs/decisions/0028-memory-and-output-guards.md)), every link in shadow mode. The classifier guard on `guard.injection@v1` is G5's next link once memory-service has a decision route. `tests/unit/test_reference_chains.py` wires the stack's own setting with the real adapters, checks the overrides agree with it, and shows what each point catches once its links enforce.

### Verdicts in Phoenix

With `GOVERNOR_MONITOR` set (the stack sends to Phoenix over `guard-telemetry`, a network only Phoenix and guard-service join), each screening is a `GUARD` span (`GUARDRAIL` in Phoenix) named for the hook that asked (`guard.webhook.request`, `guard.webhook.response`, `guard.mcp.request`, `guard.mcp.response`), holding the caller's `sub`, the run's id and the counts blocked and redacted, with one `guard.verdict` event per link and item: point, link, version, calibration, mode, verdict, acted, cached, failed, elapsed time, length and a content hash. No span or event holds the content.

### The pinned catalog at the MCP hook (G7)

Every `tools/list` response the gateway returns is compared with the catalog the engine reads (`GOVERNOR_TOOL_CATALOG`), parsed again whenever the file changes; with no catalog configured, every listing is refused, since G7 has no off mode: the hook turns each `<target>_<tool>` name back into `target/tool`, and a tool added, changed or listed twice refuses the listing (a tool left out is the gateway's role filter, not drift). An unreadable catalog refuses every listing; a missing one stops start-up. The engine's own listings (engine and catalog tokens) are left to the engine's preflight, so `mrg catalog approve --live` can re-pin a changed target.

### The live stack's classifier

`live.override.yaml` adds Jev at G1 in shadow mode. guard-service reaches it through the gateway's `decisions` listener, which binds only to the gateway's address on the guard network, with a token the engine mints for `guard-service/decisions` (audience `llm-gateway`, models `jev-1.16.0`) into a volume only the two mount, and rotates every 5 s (`GOVERNOR_DECISION_TOKENS`; record 0028).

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

- `tests/unit/`: the webhook and provenance API through the app, the MCP hook (and its gRPC server over TLS), provenance, the composition root, the stack's reference chains with the real adapters, and the classifier guard (`test_decision_guard.py`) through the root with scripted decision sources at G1, G3 and G4 on both hooks.
- `tests/redteam/`: the red-team set (seeded README injections, poisoned tool results, secret leaks, personal data in memory writes) and a clean corpus, through the stack's chains as configured; prints each link's catch rate and its flags on clean items with `-s` (record 0028).
- `tests/live/`: the classifier guard on Jev and the Haiku judge through a real agentgateway, with the real adapters and the core's records (paid, on demand: set `MRG_GUARD_DECISIONS_LIVE_URL` to a gateway that routes `jev-1.16.0` and `claude-*`, such as the one in `packages/governor-core/calibration/README.md`).
- `tests/gateway/`: guard-service in this process over TLS, behind the pinned agentgateway in Docker, on both wire protocols and the MCP listener. Run with `MRG_GUARD_GATEWAY=1 uv run pytest services/guard-service/tests/gateway` (needs Docker and openssl).
