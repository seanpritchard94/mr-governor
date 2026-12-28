# 0030. The engine's run API answers only the operator's key

- **Status:** accepted (a run-isolation fix; the review-queue section "Fix: the engine's run API answers only the operator's key" asks a human to confirm the judgment calls)
- **Date:** 2026-12-28
- **Builds on:** [0012](0012-network-isolation.md) (the worker's networks), [0028](0028-shadow-mode-and-enforcement.md) (the operator key, first on `GET /catalog/tools`)
- **Code:** `services/engine` (`api.py`: `PUBLIC_ROUTES` and the route wrapper; `wiring.py`: the key is required with a domain), `apps/mrg-cli` (`EngineClient(operator_key=...)`, `MRG_OPERATOR_KEY_FILE` for every engine command), `apps/mrg-cli/tests/compose/test_stack.py` (the probe from the worker's container), `infra/compose/README.md`

## Context

The worker must reach the engine for one thing: renewing its phase token
(`POST /tokens/refresh`, plan 2.1), which checks the token itself. Record
0012 put the worker and the engine on the `control` network, so the worker
reaches every route the engine serves, and review queue 2.5 item 5 left
that open. The run routes (`POST /runs`, `GET` and `DELETE /runs/{id}`,
`GET /runs/{id}/events`, `GET /runs/{id}/files/...`) authenticated no
caller. One run's worker could therefore cancel another run, submit one,
watch its events or read its records and artifacts. That breaks run
isolation, which the repository's CLAUDE.md lists as blocking a merge, and
it made the client a security boundary: only the worker's choice not to ask
kept it out. Record 0028 had closed the same gap for `GET /catalog/tools`
alone, with an operator key that init makes and only the engine mounts.

## Decision

1. **Every route is an operator route unless it is public.** The public
   routes are `GET /healthz`, `GET /.well-known/jwks.json` (public keys),
   `POST /tokens/refresh` (checks the phase token) and `POST /v1/logs`
   (checks the access-log key), listed in `governor_engine.api.PUBLIC_ROUTES`.
   Every other route answers only the operator's key as its bearer token,
   compared in constant time and checked before anything else, and 401
   (with `WWW-Authenticate: Bearer`) otherwise; each refusal is logged. The
   check wraps each handler when the route table is built, so a route added
   later is an operator route unless someone lists it as public.
2. **The engine fails closed without a key.** With no key configured, every
   operator route refuses everyone; with a domain configured, the engine
   refuses to start without `GOVERNOR_OPERATOR_KEY_FILE`, since its run API
   would refuse every caller.
3. **`mrg` presents the key on every call to the engine**
   (`MRG_OPERATOR_KEY_FILE`, the stack's
   `infra/compose/operator/<MRG_STACK>/operator.key`), and stops with a
   usage error before connecting when it is unset. `catalog approve` needs it
   only with `--live`; `policy compile` and `decisions calibrate` call no
   engine.
4. **The key, not a second listener.** The alternative was to serve the
   operator routes on a listener on a network the worker does not join (the
   host-facing `engine-edge`) and keep only refresh, health and the JWKS on
   `control`. It needs a fixed-subnet edge network and a second server for
   the same effect, and host callers on the loopback would still need the
   key, since the loopback is not an identity. It can be added on top of the
   key later if a deployment wants both.

## Consequences

- The worker can no longer act on any run through the engine. A compose test
  (`test_the_worker_is_refused_every_operator_route`) runs from inside the
  agent-worker container against every operator route, with no token, a
  phase token and a wrong key, and expects 401 on each, while refresh and
  the JWKS still answer the worker; the rest of the compose suites drive
  every run through `mrg` with the key.
- A unit test reads the route table from the app, so a new route that skips
  the check fails it unless it is added to `PUBLIC_ROUTES`.
- Anyone holding the key can act on every run: one operator, one key, as the
  plan has today. Per-user or per-run authorization of the run API is not in
  the plan.
- The host copy of the key is mode 644 in a gitignored, per-stack directory
  (record 0028): host users can read it, no container but init and the
  engine can.
