# infra/mock-llm

The default model provider for the compose stack and the tests (plan 3.6, first built in 1.7): Anthropic's Messages API and OpenAI's Chat Completions API, answered from one script by `governor_testkit.mock_llm` ([decision record 0013](../../docs/decisions/0013-mock-provider.md)). No token is spent; live runs set a real key on the gateway instead (2.6).

- `POST /v1/messages` and `POST /v1/chat/completions` on 8443 (HTTPS) return the script's next turn in that protocol's shape, under the wire tool names the request offered. Each answers 401 unless the gateway attached the provider key in the protocol's header (`x-api-key`, or `Authorization: Bearer`), and refuses a call that also carries a caller's token, a tool the request did not offer, or a call past the end of the script.
- A turn is text, tool calls or both, with an optional stop reason (`end_turn`, `tool_use`, `max_tokens`, `refusal`), or a scripted provider error (`{"error": {"status": 529, "kind": "overloaded_error"}}`) for fault tests.
- `PUT /_mock/script` and `GET /_mock/state` on 8080 (plain HTTP, published only on the host's loopback) load a script and show which calls arrived, on which protocol, and whether each had the key.
- A request on any other path gets 404 and a warning in the container's log (agentgateway sends a Messages call for an OpenAI model to `/v1/responses`, which the mock does not serve).

In the compose stack the gateway routes `claude-*` models to the mock as the `anthropic` provider and `anthropic/*` models (OpenRouter's ids, plan 3.1) as the `openai` provider (`infra/agentgateway/config.yaml`), with dummy keys in `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` (`MRG_PROVIDER_KEY` and `MRG_OPENAI_PROVIDER_KEY` override them).

In process, `serve_provider(MockLlm(...))` serves the provider side on a loopback port for adapter tests, and `mock_turns(...)` turns a `scripted_llm` script into the mock's turns.

Build it from the repository root: `docker build -f infra/mock-llm/Dockerfile -t mr-governor/mock-llm:dev .` (compose does).
