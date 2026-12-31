# governor-agent-worker

The agent-worker runs the agent. The engine sends it one phase visit at a time, and it runs that visit's tool-use loop to a transition with the agent runtime its settings select: the reference runtime (the default) or Pydantic AI. It keeps nothing between visits.

## Where it fits

The worker is a **service** in its own container (`agent-worker` in the [compose stack](../../infra/compose/README.md)). It is the data plane: it hosts an `AgentRuntime` (the port in `governor_core.ports.runtime`) behind an HTTPS phase-run API.

**Trust: untrusted by design.** No control depends on the worker (architecture principle 1). It holds no provider API key, no signing key and no operator key. Its only credential is each visit's phase token, which it never logs or echoes. What the agent may call is enforced at agentgateway against the token's role, not here. The worker does run the core's and the domain's gates and a budget breaker, but only so a visit can stop cleanly.

Who calls it: **the engine**, which posts each visit's `PhaseSpec` and reads its event stream.

What it calls:

- **agentgateway's MCP listener**, for the visit's tool calls, with the phase token.
- **agentgateway's LLM listener**, for model calls, with the same phase token. The gateway adds the provider key.
- **The engine's** `POST /tokens/refresh`, to renew the phase token as it ages.
- **Phoenix**, for tool and model spans, when a monitor is configured.

In compose it is on the internal `control` and `telemetry` networks only, so it has no route out and cannot reach guard-service or memory-service directly.

See the [codebase tour](../../docs/guides/codebase-tour.md) (step 5 of "Follow one run through the code") and [architecture 7.7](../../docs/design/reference-architecture.md#77-agent-harness-the-reference-runtime-and-pydantic-ai). Terms such as phase visit, phase token and gate are in the [glossary](../../README.md#words-you-will-meet).

## Using it

### The phase-run API

The wire models are in `governor_core.phase_runs`.

| Method and path | What it does |
| --- | --- |
| `POST /phase-runs` | Body: a `PhaseSpec` (`PhaseSpec.to_wire()`). Starts the visit and answers `201` with a `PhaseRunAccepted` (its `id` and `events` path). `422` for an invalid spec, an unknown phase or a model catalog mismatch; `409` if the same visit is already running |
| `GET /phase-runs/{id}/events` | Server-sent events from the visit's first event: `tool_called` for each tool call, then one of `phase_run_ended`, `phase_run_failed` or `phase_run_cancelled` |
| `GET /phase-runs/{id}` | The visit's `PhaseRunStatus` |
| `DELETE /phase-runs/{id}` | Cancel the visit; answers with its status. Cancelling a finished visit does nothing |
| `GET /healthz` | Liveness, for the container's health check |

The worker keeps finished visits only so the engine can read their events and status, and forgets the oldest beyond `GOVERNOR_FINISHED_RUNS_KEPT`.

### What happens in a visit

1. The worker builds a gate chain: the core's generic gates (`governor_core.gates`), which exit with the phase's budget-exhausted trigger, then the domain pack's `phase_gates()`.
2. It opens an MCP session on the visit's gateway URL with the visit's token. When the spec names a `refresh_url`, the token is renewed through the engine once half its lifetime has passed (`governor_runtime.token_refresh.RefreshingBearer`), and the worker stops asking once the engine refuses ([record 0011](../../docs/decisions/0011-identity-and-token-refresh.md)). Whether a token is renewed is the engine's decision.
3. Model calls carry the same visit credential, so the gateway meters them against the visit.
4. Each model call runs inside a per-call timeout and a circuit breaker that every visit shares (the breaker opens for all visits when the gateway is down). There is no retry: retries belong to the gateway. Each runtime adds a budget breaker per visit.
5. Every tool call, and on the reference runtime every model call, gets a span, nested under the engine's phase span (`PhaseSpec.span_context`).

At startup the worker builds the selected runtime once and refuses to serve if the capabilities it declares (`AgentRuntime.capabilities`) cannot honour the core's and the domain's gates (`check_runtime_supports`), so a mismatch never reaches a paid run. On the reference runtime it also refuses a visit that the engine priced from a different model catalog than its model client reads.

### Settings

`AgentWorkerSettings` (`settings.py`) reads `GOVERNOR_*` environment variables (nested fields with `__`, or the whole field as JSON).

| Variable | Default | Meaning |
| --- | --- | --- |
| `GOVERNOR_RUNTIME` | `{"kind": "reference"}` | The agent runtime: `{"kind": "reference"}`, or `{"kind": "pydantic-ai", "llm_url": ..., "llm_ca_bundle": ..., "model_catalog": ...}` |
| `GOVERNOR_MODEL` | see below | The reference runtime's `ModelClient`, an adapter selection pointed at the gateway's LLM listener. Required for the reference runtime; the Pydantic AI runtime ignores it, with a warning |
| `GOVERNOR_MODEL_RESILIENCE__TIMEOUT_SECONDS` | 300 | The longest one model call may take |
| `GOVERNOR_MODEL_RESILIENCE__BREAKER_FAILURES` | 5 | Consecutive failed model calls that open the breaker |
| `GOVERNOR_MODEL_RESILIENCE__BREAKER_RESET_SECONDS` | 30 | How long the breaker stays open before a trial call |
| `GOVERNOR_DOMAIN` | unset | The domain pack whose gates the worker runs. Without one, only the core's gates |
| `GOVERNOR_MONITOR` | `{"adapter": "none"}` | Where tool and model spans go |
| `GOVERNOR_TLS__CERTFILE`, `GOVERNOR_TLS__KEYFILE` | unset | Serve HTTPS. Without them the worker serves plain HTTP, for tests and local runs only |
| `GOVERNOR_GATEWAY_CA_BUNDLE` | system store | The CA that verifies the MCP gateway |
| `GOVERNOR_ENGINE_CA_BUNDLE` | the gateway's bundle | The CA that verifies the engine's refresh endpoint |
| `GOVERNOR_HOST`, `GOVERNOR_PORT` | `0.0.0.0`, 8080 | Where the API listens (compose sets 8443) |
| `GOVERNOR_MAX_TOKENS` | 4096 | The most output tokens per model call |
| `GOVERNOR_SUCCESS_TRIGGER` | `success` | The success trigger when no domain is configured (otherwise the lifecycle's) |
| `GOVERNOR_FINISHED_RUNS_KEPT` | 100 | How many finished visits the worker keeps for status reads |

The image sets `GOVERNOR_MODEL` to the Anthropic adapter at the gateway's LLM listener, `https://agentgateway:4443`, with no CA bundle; the compose stack overrides it to add the stack's CA (`ca_bundle`), and any other deployment needs to do the same unless the gateway's certificate is in the system store. The image also sets `PYDANTIC_AI_NO_VERSION_CHECK=1`, so Pydantic AI never calls `info.pydantic.dev`.

On the compose stack, `make stack-up MRG_RUNTIME=pydantic-ai` selects the Pydantic AI runtime (`infra/compose/runtime-pydantic-ai.yaml`), and `MRG_WIRE=openai` selects the OpenAI-wire model adapter for the reference runtime (the Pydantic AI runtime ignores it and always speaks Messages).

### Run and build

The entrypoint is `python -m governor_agent_worker`. From the repository root:

```sh
make images PROJECTS=services/agent-worker
scripts/check-image.sh mr-governor/agent-worker:dev
```

## Extension points

`wiring.py` is the worker's composition root. It selects:

| Setting | Port | How it is found | Choices in the image |
| --- | --- | --- | --- |
| `GOVERNOR_MODEL` | `ModelClient` | `governor.model` entry points | `anthropic` ([`llm-anthropic`](../../adapters/llm-anthropic/), Anthropic Messages), `openai` ([`llm-openai`](../../adapters/llm-openai/), OpenAI Chat Completions) |
| `GOVERNOR_DOMAIN` | `DomainPack` | `governor.domain` entry points | `example`, `data-science` |
| `GOVERNOR_MONITOR` | `Monitor` | `governor.monitor` entry points | `none`, `phoenix` ([`monitor-phoenix`](../../adapters/monitor-phoenix/)) |
| `GOVERNOR_RUNTIME` | `AgentRuntime` | the `kind` field in `settings.py` (not an entry point) | `reference` ([`governor-runtime`](../../packages/governor-runtime/)), `pydantic-ai` ([`runtime-pydantic-ai`](../../adapters/runtime-pydantic-ai/)) |

- **Another model provider or wire protocol**: write a `ModelClient` adapter that passes the model contract suite in [`governor-testkit`](../../packages/governor-testkit/) (`contracts/model.py`), register it under `governor.model`, and add it to this project's dependencies so the image carries it. It must take its base URL from options and hold no provider key: the gateway adds the key.
- **Another agent runtime**: implement `AgentRuntime` and pass the runtime contract suite (`contracts/runtime.py`). Runtimes are a closed choice today, so you also add a settings model with a new `kind` to `RuntimeSettings` in `settings.py` and a builder beside `reference_runtime` and `pydantic_ai_runtime` in `wiring.py`. The runtime must declare its capabilities honestly, since the startup check relies on them.
- **Gates** belong to the domain pack (`DomainPack.phase_gates()`), not to the worker.

## Tests

```sh
uv run pytest services/agent-worker
```

- `tests/unit/`: the phase-run API and visits through the real app (`test_worker.py`), the composition root and resilience decorators (`test_wiring.py`), runtime selection and the capability check (`test_runtime_selection.py`), and a slow job tool's span carrying the job's final result (`test_job_spans.py`).
- `tests/live/`: one tool loop on Claude Haiku through a real agentgateway over both wire protocols. Paid (a fraction of a cent) and skipped unless `MRG_LIVE_GATEWAY` is set; [`tests/live/README.md`](tests/live/README.md) has the steps.

## Learn more

- [Architecture 7.7](../../docs/design/reference-architecture.md#77-agent-harness-the-reference-runtime-and-pydantic-ai), the agent harness
- Decision records: [0011](../../docs/decisions/0011-identity-and-token-refresh.md) (token refresh), [0016](../../docs/decisions/0016-pydantic-ai-runtime.md) (the Pydantic AI runtime), [0034](../../docs/decisions/0034-model-client-bridge.md) (the model client bridge), [0037](../../docs/decisions/0037-runtime-comparison.md) (comparing the runtimes), [0039](../../docs/decisions/0039-trace-propagation.md) (trace propagation)
- Related: [the engine](../engine/README.md), which sends the visits, and [`governor-runtime`](../../packages/governor-runtime/), the reference loop
