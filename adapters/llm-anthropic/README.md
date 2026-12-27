# governor-llm-anthropic

A `ModelClient` adapter (port `model`, entry point `anthropic`) that speaks the Anthropic Messages protocol to the gateway's LLM listener (architecture 7.7, plan 1.5). It holds no provider key: the gateway attaches it.

Options: `base_url` (the LLM listener), `timeout_seconds` (default 300) and `ca_bundle`. It never retries; retries belong to the gateway.

It maps qualified `target/tool` names to Anthropic's `[A-Za-z0-9_-]{1,128}` per request, renders sections with `render_section`, marks the last system block and last tool for prompt caching when the request asks, and prices each call inline from `governor_llm_anthropic.catalog` (ported from GOVERNOR's `models.py`). A model the catalog cannot price is refused before any call.

Tests: `tests/unit/` checks the request shape, names, cost and errors against an `httpx2.MockTransport`; `tests/contract/` runs the `ModelClient` suite.
