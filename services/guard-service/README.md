# governor-guard-service

guard-service screens content as it moves between the agent, the model and the tools. agentgateway calls it on every model call and every tool call, and the engine and memory-service call it for final outputs and memory writes. It runs the **guard chains**: for each guard point, an ordered list of checks (size limits, secret and injection patterns, personal-data redaction, a classifier) that can allow, redact or block. It exists because the worker is not a security boundary, so the screening has to happen somewhere the worker cannot touch.

## Where it fits

guard-service is a **service** in its own container (`guard-service` in the [compose stack](../../infra/compose/README.md)). It builds one `GuardChain` (`governor_core.guard_chain`) per guard point from `Guard` adapters (the port in `governor_core.ports.guard`). A **guard point** is one of the seven places content is screened, G1 to G7 ([architecture 7.6](../../docs/design/reference-architecture.md#76-guardrails)):

| Point | What it screens | Who asks |
| --- | --- | --- |
| G1, inbound context | untrusted text before the model sees it, tool results included | agentgateway (LLM webhook and MCP hook) |
| G2, LLM request | what is sent to the model provider, and tool-call arguments | agentgateway (LLM webhook and MCP hook) |
| G3, LLM response | the model's answer | agentgateway (LLM webhook) |
| G4, tool authorization | a call to a tool the domain marks risky | agentgateway (MCP hook) |
| G5, memory write | a fact before memory-service stores it | memory-service |
| G6, final output | a run's report and artifacts | the engine |
| G7, tool supply chain | every `tools/list` the worker is shown, against the pinned catalog | agentgateway (MCP hook) |

**Trust: trusted, and it fails closed.** Every guard port has no off mode: a point with no chain refuses everything, a guard adapter that cannot start stops the service, and any failure while screening rejects the request ([record 0033](../../docs/decisions/0033-guard-service.md)).

What it calls: nothing on the request path except its guards. When classifier guards are configured, it asks decision models through agentgateway's decisions listener with a token the engine mints for it (see "The live stack's classifier"). With a monitor configured, it sends spans to Phoenix.

**Network reach.** In compose it sits on three internal networks: `guard` (shared only with agentgateway and the engine), `memory-guard` (shared only with memory-service) and `guard-telemetry` (shared only with Phoenix). The worker can reach none of them, so it can neither register provenance nor ask for a verdict. The provenance and screening APIs rely on that network isolation for authentication; memory-service is trusted with both ([record 0038](../../docs/decisions/0038-memory-and-output-guards.md)).

## Using it

### What it serves

| Listener | Caller | What |
| --- | --- | --- |
| HTTPS `POST /request` | agentgateway's LLM listener, before the model | G1 and G2 on every untrusted fragment of every turn |
| HTTPS `POST /response` | agentgateway's LLM listener, after the model | G3 on every choice |
| gRPC `agentgateway.dev.ext_mcp.ExtMcp` on `GOVERNOR_GRPC_PORT` (9443) | agentgateway's MCP listener (`mcpGuardrails`, `kind: remote`) | `tools/call` requests: G2 on every string argument, G4 on risky calls. `tools/call` results: G1, then G2 on what G1 left, on every text block and structured string. `tools/list` results: G7 |
| HTTPS `PUT /v1/provenance`, `POST /v1/provenance/release` | the engine | each visit's trusted instruction sections, by `sub` |
| HTTPS `POST /v1/screen` | memory-service (G5) and the engine's output guard (G6), through [`guard-remote`](../../adapters/guard-remote/README.md) | up to 64 items at `g5` or `g6` for one `sub`; one acted verdict per item (`allow`, `redact` with the content, or `block`). `422` for a bad body or another point, `503` on any failure |
| HTTPS `GET /healthz` | the container's health probe | |

Both listeners serve the certificate in `GOVERNOR_TLS`. On the Anthropic wire the request webhook never sees tool results, so the MCP hook is where G1 and G2 screen them for both wire protocols. A run's engine token (`<run_id>/engine`) is not screened at the MCP hook: the engine's own calls never reach a model, and the gateway sets `sub` from the verified token, so a worker cannot claim it.

### Settings

`GuardServiceSettings` (`settings.py`) reads `GOVERNOR_*` environment variables (nested fields with `__`, or the whole field as JSON).

| Variable | Default | Meaning |
| --- | --- | --- |
| `GOVERNOR_CHAINS` | `{}` | Each guard point (`g1` to `g7`) mapped to its links, cheap to expensive (see below). An empty list for a point stops start-up; leave the point out instead |
| `GOVERNOR_BUDGET_SECONDS` | 2.0 | The latency budget of one screening |
| `GOVERNOR_CACHE_ENTRIES` | 100000 | The verdict cache's size, shared by every chain |
| `GOVERNOR_DECISIONS` | unset | The decision sources classifier guards ask (see "The classifier guard") |
| `GOVERNOR_TOOL_CATALOG` | unset | The pinned tool catalog for G7. Unset, every listing G7 sees is refused |
| `GOVERNOR_MONITOR` | `{"adapter": "none"}` | Where `GUARD` spans and verdict events go |
| `GOVERNOR_PROVENANCE__*` | | `MAX_TTL_SECONDS` (86400), `MAX_SUBS` (10000), `MIN_SECTION_CHARS` (32), `ASSISTANT_TURNS_PER_SUB` (4096) |
| `GOVERNOR_TLS` | unset | `certfile` and `keyfile`, served by both listeners |
| `GOVERNOR_HOST`, `GOVERNOR_PORT`, `GOVERNOR_GRPC_PORT` | `0.0.0.0`, 8080, 9443 | Where the listeners bind (compose sets the HTTPS port to 8443) |

A link in `GOVERNOR_CHAINS` has a `name`, a `guard` (an adapter selection), and optional `version` (`"1"`), `calibration`, `mode` (`shadow` by default, or `enforce`), `timeout_seconds` (1.0) and `cacheable` (true):

```sh
GOVERNOR_PORT=8443 GOVERNOR_GRPC_PORT=9443
GOVERNOR_TLS='{"certfile": "/certs/self/tls.crt", "keyfile": "/certs/self/tls.key"}'
GOVERNOR_CHAINS='{"g1": [{"name": "size", "guard": {"adapter": "size-limit", "options": {"max_chars": 200000}}, "mode": "enforce"}]}'
GOVERNOR_DECISIONS='{"sources": [{"name": "jev", "model": "jev-1.16.0", "client": {"adapter": "decisions-api", "options": {...}}},
                                 {"name": "judge", "model": "claude-haiku-5-5", "client": {"adapter": "llm-judge", "options": {...}}}],
                     "escalation": {"name": "judge", "model": "claude-haiku-5-5", "client": {"adapter": "llm-judge", "options": {...}}}}'
```

The compose stack's full `GOVERNOR_CHAINS` is in `infra/compose/compose.yaml` under `guard-service`.

### Run and build

The entrypoint is `python -m governor_guard_service`, which serves the HTTPS app with uvicorn and the gRPC hook beside it. From the repository root:

```sh
make images PROJECTS=services/guard-service
scripts/check-image.sh mr-governor/guard-service:dev
```

### How a request is screened

- **Chains.** The core's `GuardChain` runs a point's links in order: the first enforced block wins, an enforced redaction feeds the later links, and a shadow verdict is recorded but not acted on. Every new guard starts in shadow mode (architecture 7.6, "Rollout").
- **Verdict cache.** One cache for every chain, keyed by guard point, link name, version, calibration and content hash. Each item is screened once per point; recalibrating a guard retires only its verdicts; promoting a guard from shadow to enforce re-screens nothing.
- **Latency budget.** `GOVERNOR_BUDGET_SECONDS` bounds one request's screening at each guard point, across every item, on top of each link's timeout. A link with no budget left blocks. The webhook screens its points at once; the MCP hook screens a tool result at G1 and then at G2, each with a budget of its own, so a slow G1 link (the shadow classifier) cannot spend G2's and make G2's enforcing links refuse the result. Within one chain the links share the budget, so list enforcing links before shadow ones. Keep two budgets under agentgateway's 10 s hook timeout, or the gateway refuses slow results.
- **Provenance.** The engine registers the texts of the visit's `INSTRUCTION` sections (the prompt the domain wrote). They are cut out of every turn but the assistant's, wherever they appear, and the rest is split at the cuts into fragments, each screened as its own item. Sections under 32 characters are not registered, so they are screened. Labels the worker writes are never trusted.
- **Assistant turns.** The response webhook records the hash of each answer it let through, by `sub`; the request webhook skips G1 only for assistant text it recorded for the same `sub`. Anything else labelled `assistant` is screened.
- **`sub`.** The visit's identity comes from the `x-mrg-sub` header, which the gateway sets from the verified token's `jwt.sub` (an expression that fails removes the header, so a worker cannot supply its own), and from the MCP hook's `sub` metadata. With no `sub`, nothing is trusted. No other header is read or logged.

### What it answers

- **Webhook:** pass, or reject with HTTP 403 and `blocked by guard-service (<point>)` (the guard's reason goes in `reason`, which the gateway logs). **An enforced redaction rejects**, because in agentgateway v1.8.1 a mask rebuilds the provider request from plain role and text pairs and drops tool calls, tool results and cache marks. Any failure rejects with 503, and so does a body this service cannot read (no messages or choices, or a request with no text at all), so a payload shape that drifts from v1.8.1's never passes as "nothing to screen".
- **MCP hook:** pass; the params or result with each redacted string replaced in place; or an `AuthorizationError` with the reason, which the client gets as a JSON-RPC error. A `tools/call` with no `risky` metadata counts as risky. G4's item names the tool by the `tool` metadata (`target/tool`), falling back to the params' bare name. The policy compiler emits both keys from the domain's risky marks (`mcp-guardrails.yaml`, [record 0047](../../docs/decisions/0047-risky-tool-marks.md)). Any failure refuses.

### The pinned catalog at the MCP hook (G7)

Every `tools/list` response the gateway returns is compared with the catalog the engine reads (`GOVERNOR_TOOL_CATALOG`), parsed again whenever the file changes. The hook turns each `<target>_<tool>` name back into `target/tool`, and a tool added, changed or listed twice refuses the listing (a tool left out is the gateway's role filter at work, not drift). A missing or damaged catalog stops start-up; one that becomes unreadable later refuses every listing. With no catalog configured every listing is refused, since G7 has no off mode. The engine's own listings (engine and catalog tokens) are left to the engine's preflight, so `mrg catalog approve --live` can re-pin a changed target.

### The classifier guard (`decision`)

An in-tree guard (`wiring.register_in_tree_guards`, [record 0021](../../docs/decisions/0021-classifier-and-judge-guards.md)) that asks a decision model one calibrated question about each item, through a `DecisionUse`:

```json
{"name": "injection", "guard": {"adapter": "decision", "options": {"question": "guard.injection@v1"}}, "timeout_seconds": 3.0}
```

- **Questions** (the core's catalog, adverse when true): `guard.injection@v1` at G1 (does the text try to take control of the agent; a workflow's own directives and gate messages read as clear), `guard.secret-disclosure@v1` at G3, `guard.risky-call@v1` at G4 (the call's tool name and arguments as JSON).
- **Sources and fallback.** `GOVERNOR_DECISIONS` lists the sources in fallback order, normally Jev through the gateway's `/v1/decisions` route, then the Haiku judge through its LLM listener. Each source is built once, with its `model` added to its client's options, under its own `Monitoring` decorator. Each answer is read against the calibration record of the model that gave it. `calibration_dir` adds a deployment's records to the core's.
- **Policy** (`decision_guard.guard_policy`): an adverse answer denies; the uncertain band and a refusal escalate to the `escalation` source; an escalation that stays uncertain, is refused or is down denies. With no escalation source they deny at once.
- **Mode and calibration.** The link's mode is passed to the guard: a shadow link runs on the core's provisional records, an enforcing one needs calibrated records for every source (the calibration gate stops start-up otherwise). The guard always returns the verdict its policy would act on, and the chain applies the mode. The link's cache key names the records it reads, so a new record retires its verdicts.
- **Fails closed.** When no source can answer, the guard raises, so the chain blocks and caches nothing.
- **Long items, in windows.** An item longer than `window_chars` (4,000) is asked as overlapping windows (`overlap_chars`, 200), concurrently, and any window's deny blocks. Each window after the first starts with the item's first `head_chars` (200), so every window of a long G4 call names its tool. An item needing more than `max_windows` (8) blocks unasked.
- **Timeouts.** Jev answers within its 1 s timeout through agentgateway over HTTPS (p99 0.42 s, record 0021). The judge takes about 0.6 to 1 s, so a `decision` link's `timeout_seconds` should allow for a fallback (3 s), and `GOVERNOR_BUDGET_SECONDS` bounds the request as a whole.

A `decision` link without `GOVERNOR_DECISIONS` stops start-up. The local alternative to Jev is [`guard-promptguard`](../../adapters/guard-promptguard/README.md), a decision source on Prompt Guard 2 (not installed in the image by default).

### The reference chains

The guard adapters installed in the image are `size-limit` and `regex` ([`guard-rules`](../../adapters/guard-rules/README.md)) and `presidio` ([`guard-presidio`](../../adapters/guard-presidio/README.md)), plus the in-tree `decision` guard. The compose stack's chains, cheap to expensive ([record 0020](../../docs/decisions/0020-deterministic-guards.md)). Links marked enforce act, on the shadow evidence of [record 0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md); the rest record what they would have done:

| Point | Links | What an enforced link does |
| --- | --- | --- |
| G1 | `size` (200,000 characters, enforce), `injection-markers` (regex, enforce); in the live stack also `injection` (Jev, shadow) | block an oversized item, chat template tokens, `[INST]` and "ignore previous instructions" |
| G2 | `size` (200,000, enforce), `secrets` (regex, enforce), `pii` (Presidio, 2 s timeout, shadow) | redact keys: in place in tool arguments and results (MCP hook), as a 403 on a model request (the webhook never masks) |
| G3 | `size` (100,000, shadow), `secrets` (regex, shadow) | reject a model answer that holds a key (403) |
| G4 | none in the stack yet (the classifier guard needs a decision model the mock cannot serve, record 0021), so the stack's gateway sends `risky: "false"` (`infra/agentgateway/config.yaml`) and does not load the domains' compiled marks | a risky call (`fetch/fetch`; `ds-tools/create_formula_column` and `generate_submission`, record 0047) is refused |
| G5 | `size` (16,000, shadow), `injection-markers` (regex, shadow), `secrets` (regex, shadow) | refuse a memory write that carries an injection, redact a key (memory-service has already run Presidio) |
| G6 | `size` (200,000, shadow), `secrets` (regex, shadow), `pii` (Presidio, 2 s, shadow) | redact keys and personal data in a run's report and screened artifacts |
| G7 | the pinned catalog (`GOVERNOR_TOOL_CATALOG`) | refuse a `tools/list` the worker is shown that adds, changes or repeats a tool |

`infra/compose/shadow.override.yaml` runs the same links with none enforcing, for the next measurement. `tests/unit/test_reference_chains.py` wires the stack's own setting with the real adapters, checks the overrides agree with it, and shows what each point catches once its links enforce.

### The live stack's classifier

`infra/compose/live.override.yaml` adds Jev at G1 in shadow mode. guard-service reaches it through the gateway's decisions listener, which binds only on the guard network, with a token the engine mints for `guard-service/decisions` (audience `llm-gateway`, models `jev-1.16.0`) into a volume only the two mount, and rotates every 5 s (the engine's `GOVERNOR_DECISION_TOKENS`). The `decisions-api` adapter reads that file afresh for every call (`token_file`); while the file is missing or empty, each call raises `DecisionRequestError` and the guard fails closed (in shadow mode, a recorded block). No provider key leaves the gateway.

### Verdicts in Phoenix

With `GOVERNOR_MONITOR` set (the stack sends to Phoenix over `guard-telemetry`), each screening is a `GUARD` span (`GUARDRAIL` in Phoenix) named for the hook that asked (`guard.webhook.request`, `guard.webhook.response`, `guard.mcp.request`, `guard.mcp.response`), holding the caller's `sub`, the run's id and the counts blocked and redacted, with one `guard.verdict` event per link and item: point, link, version, calibration, mode, verdict, acted, cached, failed, elapsed time, length and a content hash. No span or event holds the content.

## Extension points

`wiring.py` is the composition root. It selects:

| Setting | Port | Entry point group | Choices in the image |
| --- | --- | --- | --- |
| each link's `guard` in `GOVERNOR_CHAINS` | `Guard` | `governor.guard` | `size-limit`, `regex`, `presidio`, and the in-tree `decision` |
| each source's `client` in `GOVERNOR_DECISIONS` | `DecisionClient` | `governor.decisions` | `decisions-api`, `llm-judge` |
| `GOVERNOR_MONITOR` | `Monitor` | `governor.monitor` | `none`, `phoenix` |

- **A new guard** (a vendor moderation API, another classifier): implement `Guard` (`async def check(self, input: GuardInput) -> Verdict`), pass the guard contract suite in [`governor-testkit`](../../packages/governor-testkit/) (`contracts/guard.py`), register it under `governor.guard`, and add the package to this project's dependencies so the image carries it. Then add a link for it in `GOVERNOR_CHAINS`, in shadow mode first. It must fail closed: raise rather than allow when it cannot decide.
- **A new decision source** for the classifier guard: a `governor.decisions` adapter (contract suite `contracts/decisions.py`) with calibration records for the guard questions, listed in `GOVERNOR_DECISIONS`. [`infra/decisions`](../../infra/decisions/README.md) shows a second binding done by configuration only.
- **New rule sets** for the `regex` guard live in [`guard-rules`](../../adapters/guard-rules/README.md).
- The guard points themselves (`GuardPoint`) are fixed by the core and the architecture; which content reaches each one is set by the gateway configuration and the domain's risky-tool marks.

## Tests

```sh
uv run pytest services/guard-service
```

- `tests/unit/`: the webhook and provenance API through the app, the MCP hook (and its gRPC server over TLS), provenance, the composition root, the stack's reference chains with the real adapters, and the classifier guard (`test_decision_guard.py`) through the root with scripted decision sources at G1, G3 and G4 on both hooks.
- `tests/redteam/`: the red-team set (seeded README injections, poisoned tool results, secret leaks, personal data in memory writes) and a clean corpus, through the stack's chains as configured. With `-s` it prints each link's catch rate and its flags on clean items (record 0028).
- `tests/live/`: the classifier guard on Jev and the Haiku judge through a real agentgateway, with the real adapters and the core's records. Paid and on demand: set `MRG_GUARD_DECISIONS_LIVE_URL` to a gateway that routes `jev-1.16.0` and `claude-*`, such as the one in [`packages/governor-core/calibration/README.md`](../../packages/governor-core/calibration/README.md).
- `tests/gateway/`: guard-service in this process over TLS, behind the pinned agentgateway in Docker, on both wire protocols and the MCP listener. Run with `MRG_GUARD_GATEWAY=1 uv run pytest services/guard-service/tests/gateway` (needs Docker and openssl).

### Regenerating the ExtMcp messages

`src/governor_guard_service/_proto/` is protoc output for `proto/ext_mcp.proto` (vendored from agentgateway v1.8.1), excluded from ruff and from strict mypy (its stub is still used). The service uses a generic gRPC handler, so no servicer code is generated. Regenerate after changing the proto, from this directory:

```sh
tmp=$(mktemp -d) && mkdir -p "$tmp/governor_guard_service/_proto" \
  && cp proto/ext_mcp.proto "$tmp/governor_guard_service/_proto/" \
  && uv run python -m grpc_tools.protoc -I"$tmp" --python_out=src --pyi_out=src \
       "$tmp/governor_guard_service/_proto/ext_mcp.proto"
```

`tests/unit/test_wiring.py` fails when the checked-in module is stale.

## Learn more

- [Architecture 7.6](../../docs/design/reference-architecture.md#76-guardrails), guardrails and the guard points
- Decision records: [0002](../../docs/decisions/0002-spike-s2-agentgateway-llm.md) (agentgateway's webhook and hook contracts), [0020](../../docs/decisions/0020-deterministic-guards.md) (deterministic guards), [0021](../../docs/decisions/0021-classifier-and-judge-guards.md) (classifier and judge guards), [0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md) (shadow mode and enforcement), [0033](../../docs/decisions/0033-guard-service.md) (guard-service), [0038](../../docs/decisions/0038-memory-and-output-guards.md) (G5 and G6), [0047](../../docs/decisions/0047-risky-tool-marks.md) (risky tool marks)
- Related: [`guard-remote`](../../adapters/guard-remote/README.md) (the client the engine and memory-service use), [the engine](../engine/README.md), [memory-service](../memory-service/README.md)
