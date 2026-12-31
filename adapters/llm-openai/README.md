# governor-llm-openai

A model client that speaks the OpenAI Chat Completions protocol (`POST /v1/chat/completions`) to the gateway's LLM listener. Use it when the gateway routes to OpenAI, OpenRouter or any other provider with a compatible API. Like [`llm-anthropic`](../llm-anthropic/), it holds no provider key: the gateway attaches it.

## Where it fits

This is an adapter: it implements the `ModelClient` port (`governor_core.ports.model`). It runs in the **agent-worker**, where the reference runtime (`packages/governor-runtime`) uses it for every model call, and in any process that loads [`decisions-llm-judge`](../decisions-llm-judge/) with a `governor.model` adapter for its judge.

It calls only the gateway's LLM listener over HTTPS. The gateway checks the visit's phase token, holds the provider key, routes and prices the call, and records it in its access log. See [architecture section 7.4](../../docs/design/reference-architecture.md#74-llm-gateway-model-switching-and-observability) and the [codebase tour](../../docs/guides/codebase-tour.md).

It is built on the core's model Bridge (`governor_core.model_bridge`), the same way as `llm-anthropic`:

- `OpenAIChat` (in `governor_llm_openai.client`) is the wire protocol: pure translation, no I/O.
- `OpenAIChatClient` subclasses the core's `BridgeModelClient`, which looks the model up in the catalog, makes the call and meters its cost inline.
- `governor_llm_openai.wire` holds the Pydantic models of the request and reply bodies. Request models forbid unknown fields; reply models ignore them, so a new vendor field never breaks a call. The testkit's mock provider answers in the same shape.

## Using it

Entry point: group `governor.model`, name `openai` (`governor_llm_openai.loader:load`).

Options (`OpenAIOptions`, the same as `llm-anthropic`'s; unknown keys are rejected):

| Option | Default | Meaning |
|---|---|---|
| `base_url` | required | The gateway's LLM listener, for example `https://agentgateway:4443`. |
| `timeout_seconds` | `300` | The request timeout. The visit's deadline also bounds every call. |
| `ca_bundle` | system store | A CA bundle that verifies the listener. |
| `model_catalog` | the core's catalog | A model catalog file in place of the core's default. Use the file the engine reads. |

The agent-worker selects it with `GOVERNOR_MODEL`:

```
GOVERNOR_MODEL='{"adapter": "openai", "options": {"base_url": "https://agentgateway:4443", "ca_bundle": "/certs/ca/ca.crt"}}'
```

On the compose stack, set `MRG_WIRE=openai` when running `make` targets. The Makefile then passes `MRG_MODEL_ADAPTER=openai` to compose and binds every model tier to OpenRouter's `anthropic/claude-haiku-5.5`. The model you name must be one the gateway routes on this wire.

Translation rules (full detail in the docstring of `governor_llm_openai.client`):

- **Tool names.** Function names allow `[A-Za-z0-9_-]` up to 64 characters, so `target/tool` goes as `target__tool` (shortened with a digest past 64) and comes back qualified.
- **Messages.** System sections become one `system` message. A user turn becomes its `tool` messages first, one per result, then a `user` message with any text.
- **Tool errors.** Chat Completions has no error flag, so an error result's text is prefixed `[tool error] `.
- **Caching.** No cache markers are sent: the protocol has none. Cached-token counts in the reply are priced.
- **Thinking.** A model whose catalog entry has thinking `disabled` gets `reasoning_effort: "none"`. Reasoning text in a reply is not replayed.
- **Arguments.** A tool call whose arguments are not a JSON object is an unreadable reply (`WireFormatError`), not a guessed empty call.
- **Cost and refusal.** Each call is priced inline from the catalog, and a model the catalog cannot price is refused before any call.
- **No retries.** Retries belong to the gateway.

## Extension points

It implements `ModelClient` from `governor_core.ports.model` and passes `ModelClientContract` from `governor_testkit.contracts.model`.

Many providers already speak Chat Completions, so a new provider usually needs only a gateway route (`infra/agentgateway/models/`) and catalog entries (`governor_core/model_catalog/`), not a new adapter. For a wire format that differs, write a sibling adapter: implement the core's `WireProtocol`, subclass `BridgeModelClient`, publish a loader under `governor.model`, and run `ModelClientContract` against canned replies and the testkit's mock provider. The [`llm-anthropic` README](../llm-anthropic/README.md#extension-points) lists the steps.

## Tests

```
uv run pytest adapters/llm-openai
```

- `tests/unit/` checks request shape, names, usage, cost and errors against an `httpx2.MockTransport`, plus the loader.
- `tests/contract/` runs `ModelClientContract` against canned replies and, over HTTP, against the testkit's mock provider (`governor_testkit.mock_llm`).

## Learn more

- [Decision record 0034](../../docs/decisions/0034-model-client-bridge.md): the model client Bridge.
- [Decision record 0024](../../docs/decisions/0024-llm-listener.md): the LLM listener.
- [Decision record 0013](../../docs/decisions/0013-mock-provider.md): the mock provider.
