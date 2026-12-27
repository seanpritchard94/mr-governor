"""ds-tools' settings: the run's launch options and the container's environment (plans 1.2, 1.9).

The launcher (``launcher-docker``, 1.9) starts the container with four
variables:

- ``MRG_RUN_ID``: the run this container serves;
- ``MRG_TARGET``: the target name it is registered under (``ds-tools``);
- ``MRG_LAUNCH_OPTIONS``: the run's launch options as one JSON object,
  :class:`LaunchOptions`;
- ``MRG_RUN_STORE_ROOT``: where the run store's trees are mounted.

The launch options replace the command line of GOVERNOR's ``server.py``
``main()`` for what the container needs at start: where the dataset is, how
a directory of files is read, and the job timeout. The rest of GOVERNOR's
command line (target, group, goal, metric, target score and report metrics)
is the run's configuration, which the engine seeds through the engine-only
``seed_run_config`` tool after its preflight. The results directory is not
a launch option: it is the run's own ``results/`` tree on the run store, so
a run cannot point it at another run's files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from governor_core.types.ids import RunId

__all__ = ["ContainerSettings", "LaunchOptions", "LaunchSettings"]


class LaunchOptions(BaseModel):
    """How the container finds and loads its run's data (``MRG_LAUNCH_OPTIONS``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_path: Path
    """A CSV file, or a directory of CSV files (GOVERNOR's ``--csv`` and ``--csv-dir``)."""
    train_file: str = Field(default="train.csv", min_length=1)
    """The primary training file in a directory, loaded as ``dataset``."""
    ignore_files: frozenset[str] = frozenset({"sample_submission.csv"})
    """File names in a directory that are not loaded."""
    job_timeout: float | None = Field(default=None, gt=0)
    """Seconds a job may run (the kit's default, four hours, when unset)."""

    @field_validator("ignore_files", mode="before")
    @classmethod
    def _split(cls, value: object) -> object:
        # GOVERNOR's command line took a comma-separated list; accept it too.
        if isinstance(value, str):
            return frozenset(part.strip() for part in value.split(",") if part.strip())
        return value


class LaunchSettings(LaunchOptions):
    """The launch options and the run's results directory (``_config_results_dir``)."""

    results_dir: Path | None = None


class ContainerSettings(BaseSettings):
    """The environment the launcher sets (``MRG_*``)."""

    # extra="ignore": the kit's own MRG_MCP_* variables share the prefix.
    model_config = SettingsConfigDict(env_prefix="MRG_", extra="ignore", frozen=True)

    run_id: RunId
    """Checked as the core checks every run id, before it names a directory."""
    target: Annotated[str, Field(min_length=1)]
    launch_options: LaunchOptions
    run_store_root: Path

    def results_dir(self) -> Path:
        """The run's own artifacts tree (``runstore-fs``'s ``results/<run>``)."""
        return self.run_store_root / "results" / self.run_id

    def launch(self) -> LaunchSettings:
        return LaunchSettings(**self.launch_options.model_dump(), results_dir=self.results_dir())
