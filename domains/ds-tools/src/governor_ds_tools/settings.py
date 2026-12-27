"""ds-tools' launch options (plan 1.2 and 1.9), read from ``MRG_DS_*`` environment variables.

They replace the command line of GOVERNOR's ``server.py`` ``main()`` for
what the container needs at start: where the dataset is, how a directory of
files is read, the job timeout, and the run's results directory. The rest
of GOVERNOR's command line (target, group, goal, metric, target score and
report metrics) is the run's configuration, which the engine seeds through
the engine-only ``seed_run_config`` tool after its preflight.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

__all__ = ["LaunchSettings"]


class LaunchSettings(BaseSettings):
    """How the container finds and loads its run's data."""

    model_config = SettingsConfigDict(env_prefix="MRG_DS_", extra="forbid", frozen=True)

    data_path: Path
    """A CSV file, or a directory of CSV files (GOVERNOR's ``--csv`` and ``--csv-dir``)."""
    train_file: str = Field(default="train.csv", min_length=1)
    """The primary training file in a directory, loaded as ``dataset``."""
    ignore_files: Annotated[frozenset[str], NoDecode] = frozenset({"sample_submission.csv"})
    """File names in a directory that are not loaded (comma-separated in the environment)."""
    job_timeout: float | None = Field(default=None, gt=0)
    """Seconds a job may run (the kit's default, four hours, when unset)."""
    results_dir: Path | None = None
    """This run's results directory (``_config_results_dir``)."""

    @field_validator("ignore_files", mode="before")
    @classmethod
    def _split(cls, value: object) -> object:
        if isinstance(value, str):
            return frozenset(part.strip() for part in value.split(",") if part.strip())
        return value
