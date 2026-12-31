# governor-guard-remote

A guard that asks guard-service for its verdict over HTTPS. It lets a service outside guard-service (memory-service, the engine) use guard-service's configured chain at a guard point as if it were one local `Guard`.

## Where it fits

- **Layer:** adapter. It implements the `Guard` port (`governor_core.ports.guard`) as a client of guard-service's screening API.
- **memory-service** selects it as G5's classifier (`GOVERNOR_CLASSIFIER`), the second step of a memory write, after its own [Presidio](../guard-presidio/) redaction.
- **The engine** selects it as G6, the domain's output guard (`GOVERNOR_OUTPUT_GUARD`), which screens each run's report and the artifacts the domain names before they are written.
- **Calls:** guard-service, one `POST /v1/screen` per check (`governor_core.guard_screen`), with one item at the input's guard point and the caller's `sub`. guard-service runs that point's chain and answers with the verdict it acted on, so a shadow link never blocks or redacts.
- In the compose stack only the engine, the gateway and memory-service share a network with guard-service, so the worker cannot ask it anything. See [architecture section 7.6](../../docs/design/reference-architecture.md#76-guardrails) and [guard-service's README](../../services/guard-service/README.md).

## Using it

Entry point: group `governor.guard`, name `guard-service`. From `infra/compose/compose.yaml`:

```sh
GOVERNOR_CLASSIFIER='{"adapter": "guard-service", "options": {"url": "https://guard-service:8443", "ca_file": "/certs/ca/ca.crt"}}'     # memory-service
GOVERNOR_OUTPUT_GUARD='{"adapter": "guard-service", "options": {"url": "https://guard-service:8443", "ca_file": "/certs/ca/ca.crt"}}'   # engine
```

Options (`RemoteGuardOptions`, unknown keys rejected):

- `url` (required): guard-service's base address. It must be HTTPS, because every hop between containers is.
- `ca_file`: the CA bundle that verifies guard-service (the stack's development CA); the system store if unset.
- `timeout_seconds` (10): one check's deadline. guard-service's own request budget is shorter, so it normally answers first.

The HTTP client ignores proxy environment variables (`trust_env=False`). Call `aclose()` at shutdown to close the connection pool.

**It fails closed.** A transport error, a status other than 200, an answer that does not parse or holds the wrong number of verdicts, or a check at a point the API does not serve (only G5 and G6, `SCREENED_POINTS`) raises `GuardServiceUnavailableError`, which a chain or caller turns into a refusal. Nothing is retried here; the caller decides whether to ask again (memory-service's writes come from the engine's outbox, which does).

## Extension points

- **Which guards run** is guard-service's configuration (`GOVERNOR_CHAINS` at `g5` and `g6`), not this adapter's. Change the chain there and every caller of this adapter gets it.
- **A different remote guard service** is a sibling adapter: a class with `async check(input: GuardInput) -> Verdict`, published under `governor.guard`, that passes `governor_testkit.contracts.guard.GuardContract` and raises, never allows, when it gets no verdict.
- To screen more guard points over this API, extend `SCREENED_POINTS` and the shared models in `governor_core.guard_screen`, which guard-service and this client both use, so the two sides cannot drift.

## Tests

```sh
uv run pytest adapters/guard-remote/tests
```

- `tests/contract/` runs the `GuardContract` suite against a fake screening endpoint (`httpx2.MockTransport`), asking at G5 for the points the API does not serve.
- `tests/unit/` checks the request (point, `sub`, one item), the verdicts, the failure paths, the unserved points and the HTTPS-only loader.

## Learn more

- [Decision record 0038](../../docs/decisions/0038-memory-and-output-guards.md): the memory and output guards.
- [memory-service](../../services/memory-service/README.md) and [engine](../../services/engine/README.md): the callers.
