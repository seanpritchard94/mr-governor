# 0018. The second domain is document research, with the MCP `fetch` server as its third-party target

**Status:** Accepted (unattended; see the review queue, Phase 8.1) · **Date:** 2026-12-28 · **Subphase:** 8.1 · **Spec:** [research-domain.md](../design/research-domain.md)

## Context

Plan 8.1 asks for the second domain to be chosen and specified: phases, roles, tools and a fitness measure. Architecture 7.8 suggests a document-research workflow with its own tool server plus one third-party MCP server, and plan 8.2 asks that the gateway broker the third-party server's credentials and that its tools join the pinned catalog. The Phase 8 exit needs the domain to run end to end in compose, and CI runs compose on the mock provider with internal networks that have no route out.

So the third-party server must be real (not a server we wrote and labelled third-party), run in the stack with no internet access, behave deterministically for CI, speak MCP over HTTP (the stdio question in architecture section 11 is still open), and take a credential the gateway can broker.

## Decision

1. **The domain is document research**, grown from `domains/example` and keeping the domain id `example`: Gather, Draft and Review phases, a read-only reviewer role, and a deterministic fitness measure, `score = coverage × precision` over citations checked against the corpus, with an answer key the agent never sees. The spec gives the details.
2. **The third-party target is the MCP project's reference `fetch` server** (`mcp-server-fetch`, MIT), unmodified, in its own container with `trust: third-party`, shared by all runs. It serves streamable HTTP natively, so no stdio bridge is needed. It reads documents over HTTPS from `corpus-web`, a static file server in the stack with a development-CA certificate, under `--allowed-hosts corpus-web`, on internal networks only.
3. **The credential is brokered by agentgateway's target-level `backendAuth`**, from the gateway's environment. The `fetch` container runs a pinned, off-the-shelf TLS-terminating proxy in front of the server, which serves HTTPS (CLAUDE.md requires it between containers) and checks the credential. No other container holds the secret.
4. **`fetch/fetch` is marked risky** (6.7), because it is an egress tool, and its listing is re-checked every phase visit as a third-party target (6.6).

## Alternatives considered

- **A hosted third-party server, such as a web search API's MCP endpoint.** Real credential brokering with no proxy of our own, but it needs an account and a key, spends money per call, needs internet access the stack's networks deny, and returns different results each day, so CI could not run it and the scenarios could not assert on it. Kept as a later configuration change: the target can point at any HTTP MCP server with `backendAuth`.
- **`fetch` against the open internet.** Same nondeterminism, plus an unconfined egress tool in the stack.
- **A stdio-only server behind a stdio-to-HTTP bridge.** Would exercise the open question in architecture section 11, but adds a bridge, and the most suitable server no longer needs one. The question stays open.
- **A stub server of our own, labelled third-party.** Proves nothing about a server we do not control: its listing, its errors and its output would all be ours.
- **No credential.** `fetch` takes none, so brokering would go unproven. The proxy's check costs one small configuration file and makes brokering observable (a call without the credential gets 401).

## Consequences

- The proxy in the `fetch` container is a second component in a third-party container. It is configuration of a pinned upstream image, not code, and 8.2 picks it (Caddy by default).
- `fetch` is the first shared target that is not memory-service. If Phase 4 makes shared targets memory-specific, this domain will need a core change, which 8.4 records as a leak.
- `--allow-private-ips` disables `fetch`'s own guard against private addresses, which Docker's addresses need. The internal networks and the host allowlist replace it; the `fetch` container can reach only `corpus-web` and the gateway's address on its own network, where nothing listens (record 0012).
- The corpus is original text written for this repository, about a fictional subject, so a model cannot answer from memory and no third-party text is copied in.
- 8.2 must check, from the server's docs and a probe, that its localhost origin check does not refuse the gateway's requests.
