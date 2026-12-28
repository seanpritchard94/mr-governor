# governor-llm-openai

A `ModelClient` adapter (port `model`, entry point `openai`) that speaks the OpenAI Chat Completions protocol (`POST /v1/chat/completions`) to the gateway's LLM listener (architecture 7.4, plan 3.1). It holds no provider key: the gateway attaches it, whether the route goes to OpenAI, OpenRouter or another compatible provider.

It is the `OpenAIChat` half of the core's Bridge (`governor_core.model_bridge`): the protocol translates, `BridgeModelClient` looks the model up in the catalog, makes the call and meters its cost inline. Options are the same as `llm-anthropic`'s: `base_url` (the LLM listener), `timeout_seconds` (default 300), `ca_bundle` and `model_catalog`. It never retries.

The wire shapes it sends and reads are in `governor_llm_openai.wire`, which is also the shape a fake provider (the testkit's `mock-llm`, plan 3.6) answers in. Translation rules are in the docstring of `governor_llm_openai.client`; in short: qualified `target/tool` names go as `target__tool` (OpenAI allows 64 characters), tool results go as `tool` messages ahead of the turn's text, an error result is prefixed `[tool error]`, no cache markers are sent, and a model the catalog marks `thinking: disabled` gets `reasoning_effort: "none"`.

Tests: `tests/unit/` checks the request shape, names, usage, cost and errors against an `httpx2.MockTransport`; `tests/contract/` runs the `ModelClient` suite. `tests/live/` holds the on-demand live check through a real gateway (skipped unless `MRG_LIVE_OPENAI_GATEWAY` is set).
