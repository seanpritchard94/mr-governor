# governor-llm-anthropic

A model client that speaks the Anthropic Messages protocol (`POST /v1/messages`) to the gateway's LLM listener. It exists so the agent can call Claude models without the worker ever holding a provider key: the gateway attaches the key on the way out.

## Where it fits

This is an adapter: it implements the `ModelClient` port (`governor_core.ports.model`). It runs inside whichever container loads it:

- the **agent-worker**, where the reference runtime (`packages/governor-runtime`) uses it for every model call in a phase visit;
- any process that loads the [`decisions-llm-judge`](../decisions-llm-judge/) adapter, which selects a `governor.model` adapter for its judge model.

It calls only the gateway's LLM listener (agentgateway, HTTPS), never a provider directly. The gateway checks the visit's phase token, holds the provider key, routes the request to the provider, prices the call and records it in its access log, which becomes the audit record. See [architecture section 7.4](../../docs/design/reference-architecture.md#74-llm-gateway-model-switching-and-observability) and the [codebase tour](../../docs/guides/codebase-tour.md).

The adapter is a thin pairing on top of the core's model Bridge (`governor_core.model_bridge`):

- `AnthropicMessages` (in `governor_llm_anthropic.client`) is the wire protocol: pure translation between the core's `ModelRequest`/`ModelResponse` and the Messages wire format, with no I/O.
- `AnthropicMessagesClient` subclasses the core's `BridgeModelClient`, which looks the model up in the model catalog, makes the call and meters its cost inline.
- `Httpx2Post` (in `governor_llm_anthropic.transport`) is the HTTP transport over `httpx2`.

It uses plain HTTP, not the Anthropic SDK, so no SDK type can cross the port and nothing retries behind the caller's back ([decision record 0003](../../docs/decisions/0003-spike-s3-pydantic-ai.md)).

## Using it

Entry point: group `governor.model`, name `anthropic` (`governor_llm_anthropic.loader:load`).

Options (`AnthropicOptions`, unknown keys are rejected):

| Option | Default | Meaning |
|---|---|---|
| `base_url` | required | The gateway's LLM listener, for example `https://agentgateway:4443`. |
| `timeout_seconds` | `300` | The request timeout. The visit's deadline also bounds every call. |
| `ca_bundle` | system store | A CA bundle that verifies the listener, such as the compose stack's development CA. |
| `model_catalog` | the core's catalog | A model catalog file in place of the core's default. Give it the same file the engine reads, or a model the engine priced is refused here. |

The agent-worker selects it with `GOVERNOR_MODEL` (the `model` field of its settings). The compose stack sets:

```
GOVERNOR_MODEL='{"adapter": "anthropic", "options": {"base_url": "https://agentgateway:4443", "ca_bundle": "/certs/ca/ca.crt"}}'
```

In compose the adapter name comes from `MRG_MODEL_ADAPTER`, which the Makefile sets from `MRG_WIRE` (`anthropic` by default). The Pydantic AI runtime ignores `GOVERNOR_MODEL`; it builds its own model client (see [`runtime-pydantic-ai`](../runtime-pydantic-ai/)).

What it does on each call:

- **Tool names.** Anthropic allows `[A-Za-z0-9_-]{1,128}`, so each request maps the core's qualified `target/tool` names to `target__tool` and maps the reply's tool calls back.
- **Text.** Each prompt section is rendered with the core's `render_section`, so data is framed as data. Tool results go as `tool_result` blocks.
- **Caching.** When the request asks for prompt caching and the catalog says the model accepts cache markers, the last system block and the last tool carry `cache_control`.
- **Thinking.** The request carries the `thinking` setting the catalog gives the model, if any. Thinking blocks in a reply are not replayed.
- **Cost.** Every call is priced inline from the catalog. A model the catalog cannot price is refused before any call is made.
- **Caller token.** The Bridge sends each visit's phase token as the `Authorization` header (`BridgeModelClient.for_caller`), so the gateway can check which visit and model the call belongs to. The adapter's own configuration holds no credential.
- **No retries.** LLM retries belong to the gateway. The worker adds a timeout and a circuit breaker around the client (`GOVERNOR_MODEL_RESILIENCE__*`), not a retry.

## Extension points

It implements `ModelClient` from `governor_core.ports.model`, and passes the `ModelClientContract` suite in `governor_testkit.contracts.model`.

To speak another vendor's wire format, write a sibling adapter the way this one and [`llm-openai`](../llm-openai/) are built:

1. Implement the core's `WireProtocol` (`governor_core.model_bridge`): `name`, `path`, `headers`, `encode`, `decode` and `error_text`, with no I/O.
2. Subclass `BridgeModelClient` with your protocol, an `Endpoint` and an `HttpPost` transport.
3. Publish a loader under the `governor.model` entry point group, with a strict options model (`parse_options`).
4. Run `ModelClientContract` against it, both with canned replies and against the testkit's mock provider (`governor_testkit.mock_llm`).
5. Add a gateway route for the new wire in `infra/agentgateway`, so the gateway, not the adapter, holds the key.

To add a new Claude model, add it to the core's model catalog (`governor_core/model_catalog/`). No change here is needed.

## Tests

```
uv run pytest adapters/llm-anthropic
```

- `tests/unit/` checks request shape, tool names, catalog settings, cost, options and errors against an `httpx2.MockTransport`, plus the loader.
- `tests/contract/` runs `ModelClientContract` twice: against canned replies, and over HTTP against the testkit's mock provider, which reads the wire independently. The test's HTTP client plays the gateway and adds the provider key itself; the mock checks every call arrived on the Messages wire.

## Learn more

- [Decision record 0034](../../docs/decisions/0034-model-client-bridge.md): the model client Bridge.
- [Decision record 0013](../../docs/decisions/0013-mock-provider.md): the mock provider.
- [Decision record 0024](../../docs/decisions/0024-llm-listener.md): the LLM listener.
- [`llm-openai`](../llm-openai/): the same Bridge for the Chat Completions wire.
