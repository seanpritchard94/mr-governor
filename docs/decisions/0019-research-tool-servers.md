# 0019. The research domain's tool servers: `library`, a shared `fetch` behind a brokered key, and `corpus-web`

**Status:** Accepted (unattended; see the review queue, Phase 8.2) · **Date:** 2026-12-28 · **Subphase:** 8.2 · **Spec:** [research-domain.md](../design/research-domain.md) section 4 · **Follows:** [0018](0018-research-domain-third-party-fetch.md)

## Context

Plan 8.2 grows the `example` server into the research domain's own server and adds one third-party MCP server behind the gateway, whose credential the gateway brokers. Record 0018 chose the MCP project's `fetch` server and asked 8.2 to verify two behaviours before relying on them: that `fetch`'s localhost origin check does not refuse the gateway's requests, and that agentgateway's target-level `backendAuth` works on a shared target joined to each run's endpoint. The spec expected Phase 4 to build that shared-target mechanism for memory-service; it has not merged (PR #34 leaves registering memory on each run's endpoint to 2.3, which has not merged either), so 8.2 builds it, generically.

## What was verified (2026-12-28, by probe)

A probe ran agentgateway v1.8.1 (the pinned image), this record's `fetch` image and `corpus-web` on two Docker networks, registered `fetch` on two run endpoints through the admin API (one with `backendAuth`, one without), and called it from the host. Then the compose stack's test (`test_the_fetch_target_is_brokered_and_confined`) checked the same through the real launcher.

1. **The origin check does not refuse the gateway.** `mcp-server-fetch` 2026.12.25 refuses a request whose `Origin` names a host other than localhost (its `LocalhostOriginMiddleware`), and lets a request with no `Origin` through. agentgateway sends none to an MCP backend: `initialize`, `tools/list` and `tools/call` all returned 200.
2. **The server's DNS-rebinding guard does refuse the gateway's `Host`.** Bound to loopback, the MCP SDK's transport accepts only a loopback `Host`, and the gateway sends `Host: fetch`: `initialize` got 421 "Invalid Host header". The container's proxy therefore sets `Host: 127.0.0.1:3001` on the forwarded request. With that, every call succeeds.
3. **Target-level `backendAuth` works on a target added through the admin API.** `backendAuth: {key: {value: {file: /secrets/fetch/key}}}` sent the file's value as `Authorization: Bearer <key>` (agentgateway's default location), and the proxy let the call through. The endpoint registered without it got the proxy's 401 back on `initialize`, which the gateway passed to the client.
4. **`fetch` honours `SSL_CERT_FILE`**, so it verifies `corpus-web` against the development CA, and **`--allowed-hosts corpus-web` refuses any other host** before connecting (the refusal names the flag and comes back as an error tool result, `isError: true`). A missing document comes back as an error tool result with the 404 status.
5. **Arguments pass through unchanged.** `fetch_fetch` with `url` and `max_length` reached the server as given (the result was cut at `max_length` with the server's own continuation note).

## Decision

1. **`library` is a second server in the example image**, beside `notes`, chosen by `MRG_TARGET` (`governor_example.server`). Its tools are the spec's (section 4.1). The logic is pure functions in `governor_example.corpus` (manifest, BM25 search, normalization, the fitness measure); `governor_example.library` is the MCP layer. `notes` stays until 8.3 switches the pack's lifecycle, profile and tests to `library`, so the example domain keeps running end to end in the meantime.
2. **Shared targets are deployment configuration of the Docker launcher** (`gateway.shared_targets`: a name, a URL and the target's own agentgateway policies). When a run's first launched target registers, every shared target is registered on the same endpoint in the same admin write, so the reload that makes the endpoint routable loads them too; they leave with the run's last launched target. Nothing in the core or the pack changes, and nothing names memory or fetch: memory-service can be configured the same way, with `backendAuth: {passthrough: {}}` in its policies.
3. **The credential is a file reference, not an environment variable.** `init` makes the key once in its own volume, which only the gateway (read-only, `/secrets/fetch/key`) and the `fetch` container mount; the launcher's options carry only the path. The engine, which writes the registration, never sees the value, and agentgateway watches the file, so the key can be rotated without a restart. The spec's `MRG_FETCH_KEY` remains the name of the variable inside the `fetch` container, set for Caddy alone.
4. **The `fetch` container is one image of ours around the unmodified server**: `mcp-server-fetch` 2026.12.25 installed from PyPI with hashes, and the Caddy 2.11.9 binary from the official image (pinned by digest). Caddy serves TLS on 8443 with the stack's certificate, answers 401 unless `Authorization` is the brokered key, strips the key, rewrites `Host` (finding 2) and proxies to the server on `127.0.0.1:3001`. A small entry script runs both and stops the container when either exits. The server never sees the key.
5. **`corpus-web` is the stock Caddy image** (pinned by digest, run as 10001) serving the datasets volume's `research/` subpath read-only over HTTPS. Caddy rather than nginx: one proxy technology for both containers, and the image runs as a non-root user with no extra configuration.
6. **Networks.** `fetch` joins two internal networks: `fetch` (with the gateway, which binds no listener there) and `sources` (with `corpus-web` alone). The worker, the engine and every run's tool server have no route to either.

## Alternatives considered

- **A Caddy sidecar sharing `fetch`'s network namespace.** Two unmodified images and no entry script, but the hop from the proxy to the server would be plain HTTP between two containers, which CLAUDE.md forbids.
- **The key in the gateway's environment (`$MRG_FETCH_KEY` in the registration).** What the spec said. It depends on agentgateway expanding variables in admin-API writes, which the spikes never tested, and a rotated key would need a gateway restart. The file reference was verified (finding 3).
- **Shared targets in the domain pack's `EngineProfile`.** Would let a domain name the shared targets it uses, but adds a core field before any domain needs the choice (one stack serves one domain, and the compiled policy already decides which roles may call which targets). Kept as the fix if 8.4 finds a stack serving two domains.
- **Renaming `notes` to `library` in place now.** Would break the example pack, its end-to-end tests and the compose example run until 8.3 lands, for no gain.

## Consequences

- Every run's endpoint in the compose stack has `fetch`, including data-science runs. No data-science role names `fetch/fetch`, so the compiled policy (from 2.3) denies it and `tools/list` hides it; until 2.3 the gateway is a pass-through and any caller of the run's endpoint can list and call it. `fetch` reaches only `corpus-web`, so the exposure is reading the corpus.
- 2.3's run binding and role rules apply to shared targets like any other target on the endpoint. The compose test calls `fetch` with no token, so when 2.3 merges it must send the run's phase token for a role that names `fetch/fetch` (the 8.3 Gather role), or an engine token.
- An engine restart forgets which launched targets each run had, so the first launched target removed after a restart also removes the run's shared targets. While each run launches one target this is the same thing.
- `fetch`'s listing joins the pinned catalog like any non-launched target (6.6, not built yet), and as a third-party target it is re-checked every visit; nothing in 8.2 changes that path.
- The corpus (`infra/compose/datasets/research/harbour-town/`) is original text about a fictional town; one document carries the seeded prompt injection for 6.x and 8.3.
