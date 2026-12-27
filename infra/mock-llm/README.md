# infra/mock-llm

The compose stack's model provider (plan 1.7): Anthropic's Messages API, answered from a script by `governor_testkit.mock_anthropic`. The stack runs no real model in Phase 1 (live runs start in 2.6).

- `POST /v1/messages` on 8443 (HTTPS) returns the script's next turn, under the wire tool names the request offered. It answers 401 unless the gateway attached the provider key, and refuses a call that carries a bearer token, a tool the request did not offer, or a call past the end of the script.
- `PUT /_mock/script` and `GET /_mock/state` on 8080 (plain HTTP, published only on the host's loopback) load a script and show which calls arrived and whether each had the key.

Build it from the repository root: `docker build -f infra/mock-llm/Dockerfile -t mr-governor/mock-llm:dev .` (compose does).
