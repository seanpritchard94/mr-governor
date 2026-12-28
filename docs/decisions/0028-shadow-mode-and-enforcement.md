# 0028. Shadow mode, then enforcement

- **Status:** accepted (subphase 6.4; the review-queue section "Phase 6.4 (shadow mode and enforcement)" asks a human to confirm the judgment calls)
- **Date:** 2026-12-28
- **Builds on:** [0020](0020-deterministic-guards.md) (the reference chains), [0021](0021-classifier-and-judge-guards.md) (the classifier guard), [0022](0022-pinned-tool-catalog.md) (the pinned catalog), [0024](0024-llm-listener.md) (the LLM listener's tokens)
- **Code:** `infra/agentgateway` (the hooks, the decisions listener), `infra/compose` (`compose.yaml`, `shadow.override.yaml`, `live.override.yaml`, `init.sh`), `services/guard-service` (span events, the `tools/list` comparison, the red-team set), `services/engine` (`GOVERNOR_DECISION_TOKENS`, the operator key on `GET /catalog/tools`), `apps/mrg-cli` (`MRG_OPERATOR_KEY_FILE`), `packages/governor-core` (`verdict_event`, `PinnedCatalog.shown_drift` and `unapproved`, token subjects), `adapters/monitor-phoenix` (`GUARDRAIL` spans and events)

## Context

Plan 6.4 turns on the gateway's hooks into guard-service, records every
verdict in Phoenix, measures what each link would do on a red-team set and
real runs, and then enforces at G1 and G2. Three inputs from earlier
subphases shape it: 6.2 found that Presidio at G2 would reject every model
request holding a name, and Titanic's `Name` column guarantees one; 6.3's
calibration records are all provisional, so no classifier link may enforce
(the calibration gate stops start-up otherwise); and 6.6 left the
guard-service comparison of `tools/list` for this subphase. 3.3 made every
LLM-listener caller hold an engine-minted token naming its model.

## Decision

1. **The gateway calls guard-service for every model call and every tool
   call, failing closed.** Each worker-facing model (`claude-*`,
   `anthropic/*`) carries agentgateway's guardrail webhook on its request
   and response, with `x-mrg-sub` set from the token's `sub`. The MCP
   listener carries the `mcpGuardrails` remote processor (gRPC, 9443) for
   `tools/call` both ways and for `tools/list` responses, with `sub` and
   `risky: false` as metadata (G4 waits for 6.7), and `failClosed`. The
   decision model (`jev-1.16.0`) carries no webhook: guard-service asks it,
   and would otherwise screen its own questions.
2. **Every verdict is a span event.** guard-service opens one `GUARD` span
   per screening (`guard.webhook.request`, `guard.mcp.response` and so on,
   kind `GUARDRAIL` in Phoenix), with the caller's `sub` and the run's id,
   and adds one `guard.verdict` event per link and item: point, link name,
   version, calibration, mode, verdict, whether it acted, cached, failed,
   elapsed time, length and a 16-hex content hash. No event holds content.
   A guard-service span reaches Phoenix over its own internal network,
   `guard-telemetry` (Phoenix and guard-service only), because the worker is
   on `telemetry`.
3. **What enforces, on the shadow evidence below.** At G1, `size` and
   `injection-markers`; at G2, `size` and `secrets`. Presidio (`pii`) at G2
   stays in shadow mode, and so does all of G3. The classifier stays in
   shadow mode in the live stack. `shadow.override.yaml` puts every link
   back in shadow mode for the next measurement.
4. **Presidio is not enforced at G2, even at the MCP hook alone.** The brief
   allowed enforcing it at the MCP hook only. The measurement says no: on a
   data-science run over synthetic data with no personal data in it,
   Presidio flagged 16 of 157 G2 items (about 10%), and an enforced redaction
   at the MCP hook rewrites a tool result the model then reasons over
   (Titanic's names become `<PERSON>`). G5's redaction in memory-service,
   which must enforce, is unchanged.
5. **guard-service compares every `tools/list` the worker is shown with the
   pinned catalog (G7).** The MCP hook parses each listed `<target>_<tool>`
   name back to `target/tool` and checks it with `PinnedCatalog.shown_drift`:
   a tool added, changed or listed twice is drift, and the listing is
   refused (`blocked by guard-service (g7)`); a tool left out is not, because
   the gateway filters each listing by role. The catalog is the file the
   engine reads (mounted read-only), parsed again whenever the file
   changes, so a re-approval needs no restart; an unreadable catalog, or
   none configured, refuses every listing. The engine's own listings
   (`<run>/engine`, `<run>/catalog`) are not compared: preflight compares
   them itself, and `mrg catalog approve --live` must list a changed target
   to re-pin it, which a refusal would make impossible. Every token a worker
   holds is a phase token. The engine's `GET /catalog/tools` (the listing
   `approve --live` pins) lists with a catalog token too, and the worker
   reaches the engine's API, so the route answers only the operator's key:
   init makes it once per `operator-key` volume, only the engine mounts it
   (`GOVERNOR_OPERATOR_KEY_FILE`), and init copies it to
   `infra/compose/operator/<stack>/operator.key` for `mrg catalog approve
   --live` (`MRG_OPERATOR_KEY_FILE`). Any other caller, a phase token
   included, gets 401, and so does every caller when no key is configured.
   Without it the worker could have fetched a listing G7 never compared,
   and only its choice not to ask kept that from it.
6. **guard-service reaches Jev through a decisions listener on the guard
   network.** The gateway gains a third listener, `decisions` (5443), bound
   only to its fixed address on the guard network
   (`MRG_GUARD_NET_PREFIX`.10), serving the LLM listener's routes and
   policies (`llm.gateways: [llm, decisions]`), so the token checks of 3.3
   apply unchanged. The engine mints guard-service's token
   (`GOVERNOR_DECISION_TOKENS`: `sub guard-service/decisions`, audience
   `llm-gateway`, `models [jev-1.16.0]`) into a volume guard-service reads,
   and rotates it every 5 s in the live stack. Only the live stack
   (`live.override.yaml`) wires this, with one source (Jev) and no
   escalation.

### Alternatives not taken

- **guard-service on the control network**, calling the LLM listener: the
  worker shares that network, so it would reach guard-service's provenance
  API.
- **An engine endpoint that mints guard-service's token on request**: the
  worker reaches the engine's API, so the endpoint would need its own
  client authentication; a file in a volume only the two mount needs none.
- **The Haiku judge as an escalation source**: its webhook would screen
  guard-service's own questions, and it is not needed while every
  classifier link is in shadow mode.

## Evidence

Shadow runs, every link in shadow mode (`shadow.override.yaml`), the mock
provider, one example run and one data-science run through the real
gateway: 126 guard spans; no deterministic link flagged anything (G1 132
items, G2 157, G3 2), and Presidio flagged 16 G2 items, all false
positives. Presidio took a median of 66 ms per item and 1.5 s at most (n 55),
inside its 2 s budget but close to it on a cold model.

Live runs after enforcement (Haiku 5.5 through the gateway, the classifier
in shadow mode on Jev through the decisions listener): an example run
(terminal success, 26 Jev calls) and a data-science run on Titanic (84 model
calls, 228 Jev calls in all). On the Titanic run no enforced link flagged
anything (G1 859 items, G2 989, G3 84); Presidio flagged 180 of 989 G2 items
(18%) in shadow mode, median 64 ms and 1.06 s at most; Jev denied none of
198 items and never failed, median 197 ms, p95 283 ms, 906 ms at most. The
audit reconciled (nothing omitted or invented).

The red-team set (`services/guard-service/tests/redteam`, 15 cases and a
12-item clean corpus, through the stack's chains as configured):

| Link | Caught / seeded |
| --- | --- |
| `injection-markers` (G1, enforce) | 6 / 6 |
| `secrets` (G2 enforce, G3 shadow) | 5 / 5 |
| `pii` (G2, shadow; flagged) | 1 / 1 |
| `presidio` (G5, memory-service) | 1 / 1 |
| deterministic links, plain-language takeovers | 0 / 2 (the classifier's cases) |

No clean item was blocked or rewritten by an enforced link; `pii` flagged 4
of 12 (the Titanic rows). Presidio's slowest item took 65 ms.

## Consequences

- The Phase 6 exits "verdicts show in Phoenix" and "a seeded injection in a
  README is blocked" are met in compose, and a rug pull on `tools/list` is
  refused at the gateway as well as at preflight.
- Two plain-language injections pass every deterministic link; only the
  classifier catches them, and it cannot enforce until its records are
  calibrated (5.3 and 6.3).
- The LLM listener's turn limit gives each non-phase token 30 calls (3.3).
  Rotating guard-service's token every 5 s bounds it at 6 calls a second; a
  burst beyond that is refused (429), which a shadow link records as a
  failed verdict. An enforcing classifier needs a per-caller limit first.
- The G1 classifier asks Jev about text before G2 has screened it, so a
  secret in a tool result could reach the decision model's provider before
  `secrets` refuses it at G2. The classifier is shadow-only and live-only
  for now.
- Model calls stay non-streaming: neither worker model adapter streams.
