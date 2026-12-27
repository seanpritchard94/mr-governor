"""The run's configuration, as the seeding tool wrote it and ``get_config`` returns it.

These are the ``_config_*`` ledger keys GOVERNOR's ``server.py`` ``main()``
set from its command line (plan 1.9 lists them), less the README and results
location, which ds-tools sets from its launch options.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from governor_core.types.json import JsonObject

__all__ = ["RunConfig"]


class RunConfig(BaseModel):
    """The seeding tool's arguments, and the structured content of ``get_config``."""

    # Strict: the engine writes it (seed_run_config) and reads it back.
    model_config = ConfigDict(extra="forbid", frozen=True)

    target_col: str = Field(min_length=1)
    group_col: str | None = None
    goal: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    metric_supported: bool = True
    target_score: float | None = None
    report_metrics: tuple[str, ...] = ()

    def as_arguments(self) -> JsonObject:
        return self.model_dump(mode="json")
