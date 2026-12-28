# governor-guard-presidio

A `Guard` (architecture 7.6) that redacts personal data with [Microsoft Presidio](https://microsoft.github.io/presidio/). memory-service runs it on every write before the item is stored: G5's first step, which enforces from the start (plan 4.1, design review item 11). Entry point `governor.guard: presidio`.

- **Verdicts.** `Redact` with each finding replaced by `<ENTITY_TYPE>` when Presidio finds personal data, otherwise `Allow`. It never blocks; 6.5 adds the poisoning classifier after it.
- **Entities** (`DEFAULT_ENTITIES`): names, e-mail addresses, phone numbers, card, bank and IBAN numbers, IP and MAC addresses, crypto wallets, and US and UK identity numbers. Organizations, places, dates, nationalities and URLs are left out by default, because in what a run learns they are mostly column and library names. Options: `entities`, `score_threshold` (0.3), `language` (`en`), `spacy_model` (`en_core_web_sm`). An entity Presidio does not know stops the guard at start (the guard port fails closed).
- **Offline.** spaCy's small English model is a pinned wheel from spaCy's model releases (`[tool.uv.sources]`), and `tldextract` uses the public suffix list it ships, so the guard never reaches the network.
- **Replacement** is done here from the analyzer's spans (`replace_spans`, overlapping spans merge under the higher score) rather than by `presidio-anonymizer`, whose release pins `cryptography` below what `identity-local` needs.
- Presidio caps numpy below 2.5; the workspace overrides the cap (root `pyproject.toml`, review queue 4.1).

Tests: `tests/contract/` runs the `Guard` contract suite; `tests/unit/` checks what is redacted and what a run's facts keep, with the network refused, and the span merge.
