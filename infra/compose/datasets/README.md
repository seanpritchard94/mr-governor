# Datasets for compose runs

The stack's `init` service copies this directory into the `mrg-datasets` volume on every `up`, and the launcher mounts it read-only at `/datasets` in each ds-tools container. A run names its data there, for example `{"data_path": "/datasets/sample-classification"}`.

Only `sample-classification/` is tracked: 400 synthetic rows (`age`, `income`, `visits`, `region`) with a binary `churned` target, made with a seeded generator for the compose-layer tests. Put your own datasets here; git ignores them.
