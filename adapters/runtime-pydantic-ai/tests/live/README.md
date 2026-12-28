# Live check (plan 7.1)

One phase visit on Claude Haiku 5.5 through Pydantic AI: the runtime offers a stub `notes/add_note` tool and the finish tool, the model saves a note and finishes, and the core's generic gates run. The model's calls go through agentgateway's LLM listener, which holds the provider key; the test process holds none (its environment's `ANTHROPIC_API_KEY`, if any, is never sent: the runtime drops `x-api-key` from every request).

Run the gateway first, from the repository root, with the key in your environment (passed by name, never printed):

```sh
docker run -d --rm --name mrg-live-pydantic-ai -p 127.0.0.1:4000:4000 \
  -e ANTHROPIC_API_KEY \
  -v "$PWD/adapters/runtime-pydantic-ai/tests/live/gateway.yaml:/gateway/config.yaml:ro" \
  cr.agentgateway.dev/agentgateway:v1.8.1 -f /gateway/config.yaml
MRG_LIVE_GATEWAY=http://127.0.0.1:4000 uv run pytest adapters/runtime-pydantic-ai/tests/live -s
docker stop mrg-live-pydantic-ai
```

Without `MRG_LIVE_GATEWAY` the test is skipped. The listener is plain HTTP on the host's loopback for this on-demand check only; the compose stack's listener is HTTPS. The tools are a stub session, so no tool server or role policy is involved: this checks the model path only. A run is two or three Haiku 5.5 calls, about $0.001.
