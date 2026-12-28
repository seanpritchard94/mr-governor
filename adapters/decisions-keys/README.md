# governor-decisions-keys

A `DecisionClient` decorator (port `decisions`, entry point `decisions-keys`) that asks another decision adapter under question keys a narrow vendor accepts, and gives the answers back under the questions' own names ([decision record 0032](../../docs/decisions/0032-second-vendor-decision-model.md)).

mr-governor names questions `<use>.<question>` (`transition.justified`), and the Decisions API keys each question by its name. Google's Gemini Decision models, through OpenRouter, accept only 1 to 64 characters of `[A-Za-z0-9_-]` and answer HTTP 400 to a dot. This adapter sends `transition_justified` instead (each character outside that set becomes `_`) and changes nothing else: the version, kind, instructions and options go through as they are, so the question's calibration record still describes what the model was asked.

Options: `client`, the wrapped `governor.decisions` adapter and its options (built by name from installed entry points, so this package imports no other adapter), and `model`, passed on to the wrapped adapter's options (the engine adds each decision source's model; a different model in the wrapped options stops start-up). It holds no key and adds no circuit breaker: the wrapped adapter keeps its own.

```json
{"adapter": "decisions-keys", "options": {"client": {"adapter": "decisions-api",
  "options": {"base_url": "https://agentgateway:4443", "model_catalog": "infra/decisions/model-catalog.yaml"}}}}
```

Errors: two names that share a key, or a name over 64 characters, are a `DecisionRequestError` before any call; a wrapped reply that does not answer each key once, in order, is a `DecisionUnavailableError`.

Tests: `tests/unit/` checks the renaming, the errors and the loader (with the real `decisions-api` adapter, and its request body on a mock transport); `tests/contract/` runs the `DecisionClient` suite around a client that refuses dotted keys, so it passes only through the renaming.
