# governor-guard-presidio

A guard that finds personal data with [Microsoft Presidio](https://microsoft.github.io/presidio/) and redacts it, replacing each finding with its entity type (`<EMAIL_ADDRESS>`). It exists so that personal data never reaches stored memory, which later runs replay, and so the guard chains can watch for it in model traffic and final output.

## Where it fits

- **Layer:** adapter. It implements the `Guard` port (`governor_core.ports.guard`), which returns `Allow`, `Redact` or `Block` for one piece of content at a guard point (G1 to G7, see [architecture section 7.6](../../docs/design/reference-architecture.md#76-guardrails)).
- **memory-service** runs it on every memory write, before the item is stored: the first step of G5. This one enforces from the start, because stored memories are replayed into later runs. memory-service then sends the redacted text to guard-service's G5 chain (its classifier, through [`guard-remote`](../guard-remote/)).
- **guard-service** runs it as the `pii` link of the G2 (model request) and G6 (final output) chains in the compose stack, in shadow mode: its verdicts are recorded, not acted on. At G2 it would reject every model request holding a name, and a dataset's `Name` column guarantees one ([decision record 0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md)).
- **Calls:** nothing. It runs offline in the calling process.

## Using it

Entry point: group `governor.guard`, name `presidio`.

- memory-service: `GOVERNOR_GUARD='{"adapter": "presidio"}'` (also the default).
- guard-service: a link in `GOVERNOR_CHAINS`, for example `{"name": "pii", "guard": {"adapter": "presidio"}, "timeout_seconds": 2.0}` (see `infra/compose/compose.yaml`).

Verdicts: `Redact` with each finding replaced by `<ENTITY_TYPE>` when Presidio finds personal data, otherwise `Allow`. It never blocks.

Options (`PresidioSettings`, unknown keys rejected):

| Option | Default | Meaning |
|--------|---------|---------|
| `entities` | `DEFAULT_ENTITIES` | Presidio entity types to redact. An entity Presidio does not know stops the guard at start, because a typo would silently redact less. |
| `score_threshold` | 0.3 | Presidio's confidence floor. |
| `language` | `en` | The analyzer's language. |
| `spacy_model` | `en_core_web_sm` | The spaCy pipeline, installed as a package. |

`DEFAULT_ENTITIES` covers names, e-mail addresses, phone numbers, card and IBAN numbers, IP and MAC addresses, crypto wallets, US identity, passport, driver's licence, bank and tax numbers, the UK NHS number, and medical licences. Organizations, places, dates, nationalities and URLs are left out by default: in what a run learns ("the `city` column has 40% nulls", "LightGBM beat CatBoost") they are mostly column and library names, so redacting them would ruin the memory.

Behaviour worth knowing:

- **Offline.** spaCy's small English model is a pinned wheel from spaCy's model releases (`[tool.uv.sources]` in `pyproject.toml`), and Presidio's e-mail check reads the public suffix list that `tldextract` ships (the guard sets `TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS` empty unless the environment sets it). The guard never reaches the network.
- **Start-up cost.** Building the guard loads the spaCy model, which takes seconds. A missing model stops the service at start (the guard port fails closed).
- **One check at a time.** Presidio is synchronous and spaCy is not documented as thread-safe, so each check runs in a worker thread under one lock.
- **Replacement is done here** from the analyzer's spans (`replace_spans`; overlapping spans merge under the higher score), not by `presidio-anonymizer`, whose release pins `cryptography` below what `identity-local` needs.
- Presidio caps numpy below 2.5; the workspace overrides the cap (`override-dependencies` in the root `pyproject.toml`).

## Extension points

- **Tune what is redacted** with `entities` and `score_threshold`, or another language with `language` and `spacy_model` (the model must be installed as a package).
- **Another personal-data detector** is a sibling adapter: a class with `async check(input: GuardInput) -> Verdict`, published under `governor.guard`, that passes `governor_testkit.contracts.guard.GuardContract`. Keep vendor types inside it, and fail at start rather than run with a broken configuration (the guard port has no "off" mode).

## Tests

```sh
uv run pytest adapters/guard-presidio/tests
```

- `tests/contract/` runs the `GuardContract` suite.
- `tests/unit/` checks what is redacted and what a run's facts keep, with the network refused, and the span merge.

## Learn more

- [Architecture section 7.6](../../docs/design/reference-architecture.md#76-guardrails): guard points and chains.
- [guard-service](../../services/guard-service/README.md) and [memory-service](../../services/memory-service/README.md): where it runs.
- [Decision record 0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md): which links enforce.
