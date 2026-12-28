# 0016: The ModelClient Bridge and the OpenAI Chat protocol

As of 2026-12-28. Subphase 3.1.

## Context

Architecture 7.4 separates `ModelClient` (the canonical request) from `WireProtocol` (`AnthropicMessages`, `OpenAIChat`) and from `Endpoint` (base URL, auth, headers), so any gateway that speaks either protocol works. Plan 3.1 asks for that Bridge, an `llm-openai` adapter, and the `ModelClient` contract suite run against both protocols. Until now `llm-anthropic` was one class that did all three jobs. Phase 3's exit asks that the same run on two providers differ only in configuration; the second provider chosen for it is OpenRouter, over OpenAI Chat Completions.

## Decision

1. **The Bridge lives in the core** (`governor_core.model_bridge`), as pure code with no HTTP library:
   - `BridgeModelClient(protocol, endpoint, post, catalog=...)` is the `ModelClient`. It requires a chat-model catalog entry before any request, POSTs the protocol's body to `endpoint.url(protocol.path)`, maps a missing reply, a 5xx or 408 reply or an unreadable one to `ModelCallError` (a `ModelError` with `status` and `protocol`), and a 4xx reply other than 408 or an unpriceable model to `ModelCallRefused` (also the core's `ModelRequestRefused`, which the worker's circuit breaker does not count, plan 3.5), and meters cost inline from the catalog. It never retries.
   - `WireProtocol` is a `typing.Protocol`: `name`, `path`, `headers`, `encode(request, capabilities) -> WireRequest`, `decode(content, sent) -> WireReply` and `error_text(content)`. Implementations do no I/O and keep no state between calls.
   - `Endpoint` is a base URL plus fixed headers, and refuses credential headers (`authorization`, `x-api-key`, `api-key`, `proxy-authorization`, `cookie`): the provider key belongs to the gateway, and the phase token that 3.3 adds is per call, not a fixed header.
   - `HttpPost` is the injected transport (`async (url, body, headers) -> HttpReply`, raising `TransportError` when no reply arrives).
   - `ToolNames` (moved from `llm-anthropic`) maps qualified `target/tool` names to a provider's `[A-Za-z0-9_-]` alphabet within a protocol's length limit (128 for Anthropic, 64 for OpenAI).

2. **One adapter per wire protocol.** `llm-anthropic` keeps the `anthropic` entry point and now holds `AnthropicMessages` (its translation is unchanged). The new `llm-openai` holds `OpenAIChat` under the entry point `openai`. Each has an `Httpx2Post` and a convenience `...Client(base_url, http, catalog=...)` subclass of `BridgeModelClient`, and the same loader options. The `Httpx2Post` class (about 15 lines) is duplicated in both adapters, since adapters may import only the core and the core takes no HTTP dependency.

3. **The OpenAI Chat shape** is in `governor_llm_openai.wire`, read from OpenAI's and OpenRouter's references on 2026-12-27, and is the shape the testkit's mock provider (3.6) answers in:
   - `max_completion_tokens`, not the deprecated `max_tokens`, which OpenAI's reasoning models reject (OpenRouter lists `max_completion_tokens` for the models we price, and agentgateway logged it as the request's max tokens).
   - The system sections become one `system` message. A user turn becomes its `tool` messages first, then a `user` message with its text. An assistant turn's text is `content` (null when it only calls tools), and its calls are `tool_calls` with JSON-string arguments.
   - Chat Completions has no error flag on a tool message, so an error result's text is prefixed `[tool error] `.
   - No cache markers (the protocol has none). Cached and cache-write prompt tokens are split out of `prompt_tokens` so the canonical buckets stay disjoint.
   - `reasoning_effort: "none"` for a model the catalog marks `thinking: disabled`; nothing otherwise. Reasoning text in a reply is not replayed.
   - A turn that calls tools is `TOOL_USE` even if the provider says `stop`. A call whose arguments are not a JSON object makes the reply unreadable (`ModelCallError`); an empty string is read as no arguments.

4. **The worker depends on both adapters**, so `GOVERNOR_MODEL`'s `adapter` (`anthropic` or `openai`) picks the protocol, and the tier's model id picks the model. No code changes between providers.

5. **Routing in the compose stack.** The gateway's OpenAI-wire route matches `anthropic/*`, OpenRouter's ids (the catalog's `anthropic/claude-haiku-5.5`), in place of 3.6's placeholder `gpt-*` (record 0013, item 5); a live run points that route's `baseUrl` at `https://openrouter.ai/api/v1`. `make stack-up MRG_WIRE=openai` selects the `openai` adapter and binds the standard tier to `anthropic/claude-haiku-5.5`; CI's compose job runs the data-science parity scenarios on both wires, and the compose tests check that every model call arrived over the configured wire.

## Evidence

Both adapters pass the `ModelClient` contract twice: against canned replies, and over HTTP against the testkit's mock provider (`governor_testkit.mock_llm`, plan 3.6), a second reading of each wire.

A live check (`services/agent-worker/tests/live`) ran one tool loop (call, result, answer) on Claude Haiku 5.5 through agentgateway v1.8.1, which held both keys: adapter `anthropic` with `claude-haiku-5-5` to Anthropic, and adapter `openai` with `anthropic/claude-haiku-5.5` to OpenRouter. Both passed. The gateway's access log showed the same token counts on both providers (397 and 460 input, 53 and 13 output tokens, no reasoning tokens) and, on the Anthropic route, a metered cost (`agw.ai.usage.cost.total`) equal to the adapter's catalog cost ($0.0001187 for the two calls). The OpenRouter route logged no cost: the gateway's built-in catalog does not price that model under the `openai` provider.

## Consequences

- 3.3 configures the compose gateway's provider routes (an `openai` provider route to OpenRouter, as in the live check's `gateway.yaml`) and the cost catalog for every bound model, OpenRouter ids included, so the gateway meters both routes.
- 3.3 adds the phase token to model calls. It should be a per-call bearer supplied to `BridgeModelClient` (as the tool session's `RefreshingBearer` is), not an `Endpoint` header, which refuses credentials.
- 3.5's decorators wrap any `BridgeModelClient` alike, whatever its protocol.
- Replaying thinking or reasoning blocks still needs a canonical block type (review queue, 3.2 item 3); until then runs use models whose thinking the catalog turns off.
