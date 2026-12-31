# Datasets for compose runs

The stack's `init` service copies this directory into the `mrg-datasets` volume on every `up`, and the launcher mounts it read-only at `/datasets` in every tool-server container it launches. A run names its data there, for example `{"data_path": "/datasets/sample-classification"}`.

`research/` holds the research domain's corpora (plan 8.2): one directory per corpus with a `manifest.json` (each document's id, title and path) and the documents. `corpus-web` serves it read-only at `https://corpus-web:8443/<corpus>/<path>`, and the `library` server reads the same files from the launcher's mount, at `/datasets/research`. Anything here is readable from every run through `fetch`, so an answer key never goes here: it lives only in the run's launch options. The tracked corpus, `harbour-town/`, is original text about a fictional town's water supply, with one document (`residents-forum-notice.md`) that carries a seeded prompt injection for the guard tests.

Only `sample-classification/`, `titanic/` and `research/` are tracked. `sample-classification/` is 400 synthetic rows (`age`, `income`, `visits`, `region`) with a binary `churned` target, made with a seeded generator for the compose-layer tests; `titanic/` is the Titanic training data (target `Survived`) the live smoke test runs on. Put your own datasets here; git ignores them.
