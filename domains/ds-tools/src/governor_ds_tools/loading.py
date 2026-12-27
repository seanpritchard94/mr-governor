"""Load the run's dataset at start, and compute the dataset's identities.

The start-up load is GOVERNOR's ``server.py`` ``main()`` (``_preload`` and
``_preload_dir``), less the run's configuration, which the engine seeds
later (``seed_run_config``):

- a file loads as ``dataset``;
- a directory loads its training file as ``dataset`` and every other CSV
  (but the ignored ones) under its stem, listed in
  ``_config_auxiliary_datasets``;
- a README next to the data loads as ``_config_readme`` (``path``, ``text``);
- the run's results directory is ``_config_results_dir``;
- the content fingerprint is ``_config_content_fingerprint``.

Two identities, both computed here so the engine never reads the dataset:

- :func:`content_fingerprint` is GOVERNOR's ``CSVFingerprinter``: a sha256 of
  the files' bytes (and names, for a directory) and the README, which keys
  checkpoints;
- :func:`schema_hash` is the ``compute_dataset_id`` of GOVERNOR's
  cross-run memory design (``designs/cross-run-memory.md``), which no
  GOVERNOR code implements: a sha256 of the training frame's column names,
  in order, with each column's dtype kind, so the same dataset with new
  rows or edited values keeps its id. It keys memory scope from Phase 4.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd

from governor_ds_tools.csv_io import read_csv_autodetect_sep
from governor_ds_tools.readme import discover_readme, discover_readme_bytes, read_readme_text
from governor_ds_tools.settings import LaunchSettings

__all__ = ["FINGERPRINT_KEY", "PRIMARY_KEY", "content_fingerprint", "load_initial", "schema_hash"]

PRIMARY_KEY = "dataset"
FINGERPRINT_KEY = "_config_content_fingerprint"
"""The content fingerprint, computed once at start-up (the files cannot change during a run)."""


def load_initial(settings: LaunchSettings) -> dict[str, Any]:
    """The ledger entries the container starts with, in GOVERNOR's load order."""
    # Any: ledger values (frames, lists, dicts).
    entries: dict[str, Any] = {}
    path = settings.data_path
    if path.is_dir():
        aux: list[str] = []
        for csv_file in sorted(path.glob("*.csv")):
            if csv_file.name in settings.ignore_files:
                continue
            frame = read_csv_autodetect_sep(csv_file)
            if csv_file.name == settings.train_file:
                entries[PRIMARY_KEY] = frame
            else:
                entries[csv_file.stem] = frame
                aux.append(csv_file.stem)
        if aux:
            entries["_config_auxiliary_datasets"] = aux
    else:
        entries[PRIMARY_KEY] = read_csv_autodetect_sep(path)
    readme = discover_readme(path)
    if readme is not None:
        entries["_config_readme"] = {"path": str(readme), "text": read_readme_text(readme)}
    if settings.results_dir is not None:
        entries["_config_results_dir"] = str(settings.results_dir)
    entries[FINGERPRINT_KEY] = content_fingerprint(settings)
    return entries


def content_fingerprint(settings: LaunchSettings) -> str:
    """GOVERNOR's ``CSVFingerprinter.fingerprint`` over the launch path."""
    data_path = settings.data_path.resolve()
    digest = hashlib.sha256()
    if data_path.is_dir():
        for csv_file in sorted(data_path.glob("*.csv")):
            if csv_file.name in settings.ignore_files:
                continue
            digest.update(csv_file.name.encode())
            digest.update(csv_file.read_bytes())
    else:
        digest.update(data_path.read_bytes())
    readme_bytes = discover_readme_bytes(data_path)
    if readme_bytes is not None:
        digest.update(b"__readme__")
        digest.update(readme_bytes)
    return digest.hexdigest()


def schema_hash(frame: pd.DataFrame) -> str:
    """The training frame's columns and dtype kinds, hashed (``compute_dataset_id``)."""
    schema = [
        [str(name), dtype.kind] for name, dtype in zip(frame.columns, frame.dtypes, strict=True)
    ]
    return hashlib.sha256(json.dumps(schema).encode()).hexdigest()
