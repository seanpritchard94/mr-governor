# governor-decisions-keys

A decorator for another decision client that sends each question under a key a narrow vendor accepts, and gives the answers back under the question's own name. It exists so a decision model that rejects dots in question keys can still be bound without changing any question ([decision record 0032](../../docs/decisions/0032-second-vendor-decision-model.md)).

## Where it fits

- **Layer:** adapter, and a Decorator over the `DecisionClient` port (`governor_core.ports.decisions`). It implements the same port it wraps.
- **Runs in:** the service that asks the question. The engine installs it; guard-service and memory-service do not.
- **Calls:** only the wrapped decision adapter, which it builds by name from installed entry points, so it imports no other adapter. It holds no key.

mr-governor names questions `<use>.<question>` (`transition.justified`), and the Decisions API keys each question by its name. Google's Gemini Decision models, through OpenRouter, accept only 1 to 64 characters of `[A-Za-z0-9_-]` and answer HTTP 400 to a dot. This adapter sends `transition_justified` instead (each character outside that set becomes `_`) and changes nothing else. The version, kind, instructions and options go through as they are, so the question's calibration record still describes what the model was asked.

## Using it

Entry point: group `governor.decisions`, name `decisions-keys`. Select it as a decision source's `client`, with the real adapter inside it. [`infra/decisions`](../../infra/decisions/README.md) binds `gemini-decision-2` this way in the engine's `GOVERNOR_TRANSITION_CHECK`:

```yaml
sources:
  - name: decisions-api
    model: gemini-decision-2
    client:
      adapter: decisions-keys
      options:
        client:
          adapter: decisions-api
          options: {base_url: "https://agentgateway:4443", model_catalog: infra/decisions/model-catalog.yaml}
```

Options (`SafeKeyOptions`, unknown keys rejected):

- `client` (required): the wrapped `governor.decisions` adapter and its options. It cannot be `decisions-keys` itself.
- `model`: passed on to the wrapped adapter's options. The service adds each source's `model` here; a different `model` already in the wrapped options stops start-up.

It adds no circuit breaker: the wrapped adapter keeps its own. Errors:

- Two names that share a key, or a key over 64 characters, raise `DecisionRequestError` before any call (no breaker counts it).
- A wrapped reply that does not answer each key once, in order, raises `DecisionUnavailableError`.

## Extension points

- It implements `DecisionClient`, so it composes with any decision adapter: put it around whichever source a vendor needs it for.
- The key rule is `wire_key` and `MAX_KEY_LENGTH` in `governor_decisions_keys.client`. A vendor with a different key rule would need a sibling decorator (or a new option here) that passes `governor_testkit.contracts.decisions.DecisionClientContract`, published under `governor.decisions`.

## Tests

```sh
uv run pytest adapters/decisions-keys/tests
```

- `tests/unit/` checks the renaming, the errors and the loader, with the real `decisions-api` adapter and its request body on a mock transport.
- `tests/contract/` runs the `DecisionClientContract` suite around a client that refuses dotted keys, so it passes only through the renaming.

## Learn more

- [Decision record 0032](../../docs/decisions/0032-second-vendor-decision-model.md): the second-vendor binding.
- [`decisions-api`](../decisions-api/): the adapter it normally wraps.
