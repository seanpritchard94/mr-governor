# 0009. The compose stack

- **Status:** accepted (made without a human in the loop; the review queue's "Phase 1.7" section asks for confirmation)
- **Date:** 2026-12-27
- **Feeds:** 1.8, 2.3, 2.5, 2.6, 6.6

## Context

Plan 1.7 brings the whole system up from one compose file: a development CA, agentgateway as a pass-through for its MCP and LLM listeners, the engine with access to the Docker Engine API and the run-store volume, and `mrg-cli`. Phase 1 runs scripted scenarios only, so the model is a mock, and no real provider key may be used. Architecture section 9 names step-ca or mkcert for the CA, and 1.9 left two questions for compose: how a launched container's TLS certificate covers its per-run alias `<target>-<run_id>`, and where agentgateway's backend TLS goes.

## Decision

1. **The CA is a short `openssl` script** (`infra/certs/generate.sh`), run by a one-shot `init` service into a `mrg-certs` volume, not step-ca or mkcert (a departure from architecture section 9's example). It needs no extra image or host tool, keeps the CA key in a directory no service mounts, and gives each service a directory of its own. Each service mounts only its own directory and the CA certificate.
2. **Launched tool servers share one certificate for `tool-server.mrg.internal`,** and agentgateway verifies them against that name: the launcher's `target_policies` set `backendTLS: {root: <CA>, hostname: tool-server.mrg.internal}`. A certificate per run alias would need a CA in the engine, and a wildcard would constrain run ids to one DNS label. All tool-server containers already share the certificate's key, so a name per run would add no isolation now; per-run identity (mTLS, 2.x) can replace it.
3. **One domain per stack.** `MRG_DOMAIN` selects the pack the engine and the worker serve (`example` by default, or `data-science`); both images ship both in-tree packs and the Phoenix monitor, found by entry point. Serving two domains at once would need an engine per domain or a domain per run, which the run API does not have.
4. **The model is a mock of Anthropic's Messages API** (`governor_testkit.mock_anthropic`, image `infra/mock-llm`; since 3.6 `governor_testkit.mock_llm`, which also serves OpenAI's Chat Completions API: [record 0013](0013-mock-provider.md)), behind the gateway's real `anthropic` provider. It answers from a script loaded over a control port on the host's loopback, and refuses any call that lacks the dummy provider key the gateway holds, or that carries a bearer token. The gateway's config names the key by variable (`apiKey: $ANTHROPIC_API_KEY`), so admin API writes never copy its value into the file.
5. **The gateway's config is seeded, in place, on every `up`,** with a fresh `config.session.key`, into a writable volume (review queue, spikes S1 and S2, item 9). Registrations from an earlier stack are dropped with it.
6. **The engine's run API serves a run's records and artifacts** (`GET /runs/{run_id}/files/{records|artifacts}[/{name}]`), read from the run store, so `mrg results` can fetch them without a host mount. Checkpoints are never served.
7. **Approved images are the ones just built.** `make stack-up` builds every image, then sets the engine's `images` from `docker image inspect --format '{{.Id}}'` (1.9 item 5). Plain `docker compose up` refuses to start without them.
8. **Four networks** as a first cut of 2.5: `control` (engine, worker, gateway), `tools` (gateway and launched tool servers), `provider` (gateway and mock) and `telemetry` (Phoenix, engine, worker). Not enforced yet: the gateway's admin API listens on `control`, which the worker can reach. **Replaced in 2.5** ([record 0012](0012-network-isolation.md)): one network per launch instead of `tools`, the listeners bound to the gateway's control address, and the admin API on a Unix socket.

## Consequences

- An example run and a data-science run pass through the stack with `mrg` (`make stack-test`), and the engine's and worker's spans reach Phoenix, including `grid_search`'s polled final result.
- 2.3 changes `config.yaml` (jwtAuth, compiled rules) and may move the gateway to `config.storage.mode: hybrid`; 2.5 moves the admin API off the worker's network.
- 2.6 points `baseUrl` at Anthropic and gives the gateway a real key, outside the repository.
- The volumes and the `mrg-tools` network have fixed names, so one stack runs per Docker host. (2.5 removed `mrg-tools` and named the volumes after `MRG_STACK`.)
