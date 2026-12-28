# governor-llm-anthropic

A `ModelClient` adapter (port `model`, entry point `anthropic`) that speaks the Anthropic Messages protocol to the gateway's LLM listener (architecture 7.7, plan 1.5). It holds no provider key: the gateway attaches it.

Options: `base_url` (the LLM listener), `timeout_seconds` (default 300), `ca_bundle` and `model_catalog` (a catalog file in place of the core's default; give it the file the engine reads). It never retries; retries belong to the gateway.

It is the `AnthropicMessages` half of the core's Bridge (`governor_core.model_bridge`, plan 3.1): the protocol translates, and `BridgeModelClient` makes the call and meters it. It maps qualified `target/tool` names to Anthropic's `[A-Za-z0-9_-]{1,128}` per request and renders sections with `render_section`. Everything model-specific comes from the core's model catalog (`governor_core.model_catalog`, plan 3.2): it marks the last system block and last tool for prompt caching only when the request asks and the model accepts cache markers, sends the `thinking` setting the catalog gives the model (none for the models that always think), and prices each call inline. A model the catalog cannot price is refused before any call.

Tests: `tests/unit/` checks the request shape, names, catalog settings, cost, options and errors against an `httpx2.MockTransport`; `tests/contract/` runs the `ModelClient` suite.
