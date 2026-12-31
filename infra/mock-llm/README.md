# infra/mock-llm

A scripted stand-in for the model providers. It speaks Anthropic's Messages API and OpenAI's Chat Completions API and answers each call with the next turn of a script, so the compose stack and its tests run the real worker, model adapters, gateway and agent runtime without spending a token.

## Where it fits

This is the image for the `mock-llm` service in the [compose stack](../compose/README.md), the stack's default model provider. The server itself is Python code in the testkit, `governor_testkit.mock_llm` (`packages/governor-testkit`); this directory holds only its `Dockerfile`.

```mermaid
flowchart LR
  worker["agent-worker"] -->|"phase token"| gw["agentgateway<br/>LLM listener"]
  gw -->|"provider key, no caller token"| mock["mock-llm :8443"]
  tests["compose tests (host)"] -->|"script, state"| ctl["mock-llm control :8080"]
```

The gateway routes `claude-*` models to it as the `anthropic` provider and `anthropic/*` models (OpenRouter's ids) as the `openai` provider (`infra/agentgateway/models/mock.yaml`). It sits on the `provider` network with the gateway alone. Live runs replace it with real providers (`make live-up`).

## Using it

### The provider API (HTTPS, port 8443)

- `POST /v1/messages` (Anthropic) and `POST /v1/chat/completions` (OpenAI) return the script's next turn in that protocol's shape, under the wire tool names the request offered.
- Each call must carry the provider key the mock was started with, in the protocol's own header (`x-api-key`, or `Authorization: Bearer`). Without it the answer is 401, as a provider would give. The gateway attaches the key; the worker never holds it.
- A call is refused with 400 if it also carries a caller's token (the gateway must not forward the worker's credentials), names a tool the request did not offer, or comes after the end of the script.
- Any other path gets 404 and a warning in the container's log. (agentgateway sends a Messages call for an OpenAI model to `/v1/responses`, which the mock does not serve.)

### The script

A script is a list of turns, consumed one per call across the whole stack, so the stack runs one scripted run at a time. A turn holds text, tool calls or both, with an optional stop reason (`end_turn`, `tool_use`, `max_tokens`, `refusal`), or a scripted provider error in their place for fault tests, such as `{"error": {"status": 529, "kind": "overloaded_error"}}`. A tool call names its tool as the runtime does (`library/save_evidence`, or the finish tool `signal_transition`), and the mock sends it under the wire name the request offered.

### The control API (plain HTTP, port 8080)

- `PUT /_mock/script` loads a script.
- `GET /_mock/state` shows which calls arrived, on which protocol, and whether each had the key.

Compose publishes it on the host's loopback only, at `127.0.0.1:${MRG_MOCK_LLM_CONTROL_PORT:-18080}`, so the test driver needs no certificate. The scenarios in `apps/mrg-cli/tests/compose/scenarios/` load their scripts this way.

### Settings

The server reads `MRG_MOCK_LLM_*` variables:

| Variable | Default | What it is |
|---|---|---|
| `MRG_MOCK_LLM_API_KEY` | (required) | The provider key the gateway must attach. A dummy: never a real key. |
| `MRG_MOCK_LLM_OPENAI_API_KEY` | none | A different key for OpenAI's wire, if the gateway holds one. |
| `MRG_MOCK_LLM_PORT` | `8443` | The HTTPS port. |
| `MRG_MOCK_LLM_CONTROL_PORT` | `8080` | The control port inside the container. Compose reuses the same name for the host-side port it publishes (default `18080`) and never passes it into the container. |
| `MRG_MOCK_LLM_TLS_CERT_FILE`, `MRG_MOCK_LLM_TLS_KEY_FILE` | (required) | Its certificate, from [`infra/certs`](../certs/README.md). |

In compose the keys are the dummies `mock-provider-key` and `mock-openai-provider-key`, given to both the mock and the gateway (as `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`). `MRG_PROVIDER_KEY` and `MRG_OPENAI_PROVIDER_KEY` override them. Never put a real key there: the mock receives it too.

### Building it

Build from the repository root (compose does this for you):

```sh
docker build -f infra/mock-llm/Dockerfile -t mr-governor/mock-llm:dev .
```

The image installs `governor-testkit` from the lockfile, runs `python -m governor_testkit.mock_llm` as a non-root user, and checks health on the control port's `/healthz`.

## Extension points

- **In process, for adapter tests:** `serve_provider(MockLlm(...))` serves the provider side on a loopback port, and `mock_turns(...)` turns a `scripted_llm` script into the mock's turns. Use these to test a new model-client adapter against a provider-shaped server with no network.
- **Another wire protocol:** add a wire to `governor_testkit/mock_llm/wire.py`, beside the Messages and Chat Completions ones, and a route for it in `models/mock.yaml`.
- **Your domain's scenarios:** write a scripted scenario like those in `apps/mrg-cli/tests/compose/scenarios/`, so `make stack-test` covers your domain on the mock.

## Tests

- `uv run pytest packages/governor-testkit/tests/unit/test_mock_llm.py`: the mock itself, in process.
- `make stack-up`, then `make stack-test`: the compose tests drive scripted runs through the gateway to this container, on either wire (`MRG_WIRE=anthropic` or `openai`), and check that every model call came over the expected wire.

## Learn more

- [Decision record 0013](../../docs/decisions/0013-mock-provider.md): the mock provider
