# 0012: The mock provider on both wire protocols

As of 2026-12-28. Subphase 3.6.

## Context

Plan 3.6 asks for a `mock-llm` container in the testkit that serves scripted completions on both wire protocols (architecture 7.4: `AnthropicMessages` and `OpenAIChat`), so the reference runtime, and Pydantic AI later, can run the parity scenarios through the real LLM gateway without spending tokens. Subphase 1.7 had already built one for Anthropic's Messages API only (`governor_testkit.mock_anthropic`, image `infra/mock-llm`, record 0009 item 4), and 1.8 runs eight parity scenarios through it in the compose stack (record 0010 item 9). The OpenAI adapter (`llm-openai`, 3.1) is built in parallel and has not merged.

## Decision

1. **One mock, one script, two protocols.** The module becomes the package `governor_testkit.mock_llm`: `script` (the protocol-neutral turns and the call records), `wire` (one `Wire` per protocol: read the request, check the credential header, write a turn or an error in the provider's shape) and `server` (the provider app, the control app, settings and `serve_provider`). `POST /v1/messages` and `POST /v1/chat/completions` consume the same script, so a test can mix protocols in one run. `mock_anthropic` is removed, not kept as an alias: nothing outside the repository imports it.
2. **Credentials per protocol.** Anthropic's key is `x-api-key`; OpenAI's is `Authorization: Bearer`, the header a caller's token would use. The mock records `had_provider_key` and `had_caller_token` for each call (renamed from `had_api_key` and `had_bearer`, which only made sense on Anthropic's wire). On OpenAI's wire a caller token is any bearer that is not the provider key, so a call passes only if the gateway replaced the caller's credential with its own. The OpenAI key is a separate setting (`MRG_MOCK_LLM_OPENAI_API_KEY`, defaulting to the Anthropic key), and the gateway holds it in `OPENAI_API_KEY`, so a live run that sets a real Anthropic key never sends it to the mock on the OpenAI route.
3. **Tool names are matched, not mapped.** A scripted call names the tool as the runtime does (`notes/add_note`). The mock answers with whichever offered wire name matches it: the name itself, `/` as `__` (`llm-anthropic`'s rule), or that with every other character outside `[A-Za-z0-9_-]` as `_`. It does not copy one adapter's map, so `llm-openai` needs no change to the mock unless it picks a different rule.
4. **Faults and stop reasons are scriptable.** A turn may set `stop` (`end_turn`, `tool_use`, `max_tokens`, `refusal`; mapped to OpenAI's `stop`, `tool_calls`, `length`, `content_filter`) or be an `error` (status and provider error type) in place of a completion. 3.5's breaker and timeout decorators and 3.3's failover can be tested through the real gateway without a provider outage.
5. **The gateway routes `gpt-*` to the mock as an OpenAI provider** (`infra/agentgateway/config.yaml`), next to the existing `claude-*` Anthropic route. 3.1 and 3.3 own the final model list; the pattern is a placeholder for any OpenAI-protocol model id.
6. **The tests use the mock by default on the real path.** The example domain's end-to-end tests run three scenarios twice, once on the scripted model and once on the real `llm-anthropic` adapter over HTTP against the mock (`serve_provider`, with `mock_turns` translating the same script). The compose stack's stack test sends one call per protocol through the real gateway from the worker's container. The compose parity layer already ran through the mock and is unchanged apart from the import.

## What the real gateway did (agentgateway v1.8.1, measured)

Measured with the stack's gateway image and configuration, the mock container and a client on a private Docker network:

| Request to the LLM listener | Model | What reached the mock |
|---|---|---|
| `POST /v1/messages` | `claude-haiku-4-5` | `/v1/messages`, `x-api-key` set, the caller's bearer stripped |
| `POST /v1/chat/completions` | `gpt-mock` | `/v1/chat/completions`, the caller's bearer replaced by the provider key |
| `POST /v1/chat/completions` | `claude-haiku-4-5` | `/v1/messages`: the gateway translated Chat Completions to Messages and the reply back |
| `POST /v1/messages` | `gpt-mock` | `/v1/responses` (OpenAI's Responses API), which the mock does not serve: the client got 404 |

## Consequences

- 3.1's `llm-openai` contract and end-to-end tests can point at `serve_provider` with no fake transport of their own, and the compose stack can run the parity scenarios on the OpenAI wire by switching the worker's model adapter and model id, once 3.1 lands.
- The gateway translates between protocols: a worker on OpenAI's wire can reach an Anthropic model. A worker on Anthropic's wire calling an OpenAI-provider model goes upstream as the Responses API, so the mock would need a third route for that pairing. It is not added: architecture 7.4 names two protocols, and the plan's runtimes pick the protocol that matches the provider.
- The script is still one queue for the whole stack, so compose tests run one run at a time. Scripts keyed by run (for example by a header the gateway sets from the token's `run_id`) wait until a phase needs concurrent runs through the mock.
- What this does not prove: a live model (2.6), and the gateway's token checks and limits on the LLM listener (3.3).
