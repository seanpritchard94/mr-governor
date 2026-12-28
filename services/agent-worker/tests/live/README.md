# Live bridge check (plan 3.1)

One tool loop (a tool call, its result, a final answer) on Claude Haiku 5.5 through two providers: Anthropic over the Anthropic Messages protocol (`GOVERNOR_MODEL` adapter `anthropic`, model `claude-haiku-5-5`) and OpenRouter over the OpenAI Chat Completions protocol (adapter `openai`, model `anthropic/claude-haiku-5.5`). The two cases differ only in configuration: the adapter name and the model id.

The test process holds no provider key. It talks to agentgateway, which holds both keys, so run the gateway first, from the repository root, with the keys in your environment (they are passed by name and never printed):

```sh
docker run -d --rm --name mrg-live-bridge -p 127.0.0.1:4000:4000 \
  -e ANTHROPIC_API_KEY -e OPENROUTER_API_KEY \
  -v "$PWD/services/agent-worker/tests/live/gateway.yaml:/gateway/config.yaml:ro" \
  cr.agentgateway.dev/agentgateway:v1.8.1 -f /gateway/config.yaml
MRG_LIVE_GATEWAY=http://127.0.0.1:4000 uv run pytest services/agent-worker/tests/live -s
docker stop mrg-live-bridge
```

Without `MRG_LIVE_GATEWAY` the test is skipped. The listener is plain HTTP on the host's loopback for this on-demand check only; the compose stack's listener is HTTPS. Both models are in the core's default model catalog. A run costs about $0.0003.
