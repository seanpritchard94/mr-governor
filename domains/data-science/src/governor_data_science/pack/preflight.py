"""DS preflight (plan 1.3): the pre-run checks from GOVERNOR's ``runner.py`` and ``WorkflowEngine.run()``.

In order, before any paid call:

1. validate the run parameters and the goal (``auto`` or a declared goal);
2. inspect the loaded dataset through ds-tools (``inspect_dataset``): the
   header, a profile of the target column, the content fingerprint and the
   schema hash. The engine never reads the dataset itself;
3. halt if the target column is missing; infer the goal from the target's
   profile when it is ``auto`` (GOVERNOR's ``_infer_goal_from_target``);
4. halt if the goal needs a ds-tools capability the container lacks
   (GOVERNOR's ``_check_goal_deps`` for forecasting);
5. resolve the metric and target score from the goal's defaults, and halt
   if ds-tools cannot compute the metric (GOVERNOR's ``metric_unsupported``);
6. seed the run's configuration (``seed_run_config``) and proceed with the
   goal and the subject's identity.

GOVERNOR raised ``SystemExit`` for most of these; here each is a typed
:class:`~governor_core.engine_policy.Halt` with a short reason code.
"""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "HALT_BAD_PARAMETERS",
    "HALT_GROUP_NOT_FOUND",
    "HALT_INSPECTION_FAILED",
    "HALT_METRIC_UNSUPPORTED",
    "HALT_MISSING_CAPABILITY",
    "HALT_TARGET_NOT_FOUND",
    "HALT_UNKNOWN_GOAL",
    "Capabilities",
    "DatasetInspection",
    "MetricCheck",
    "TargetProfile",
    "infer_goal",
]

HALT_BAD_PARAMETERS: Final = "bad_parameters"
HALT_UNKNOWN_GOAL: Final = "unknown_goal"
HALT_INSPECTION_FAILED: Final = "inspection_failed"
HALT_TARGET_NOT_FOUND: Final = "target_not_found"
HALT_GROUP_NOT_FOUND: Final = "group_not_found"
HALT_MISSING_CAPABILITY: Final = "missing_capability"
HALT_METRIC_UNSUPPORTED: Final = "metric_unsupported"
"""GOVERNOR's ``termination_reason`` for the same halt."""


class _Result(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class TargetProfile(_Result):
    """The target column's non-null values, as ds-tools profiles them."""

    numeric: bool
    n_rows: int = Field(ge=0)
    n_unique: int = Field(ge=0)


class DatasetInspection(_Result):
    """``inspect_dataset``'s structured content."""

    columns: tuple[str, ...]
    target: TargetProfile | None = None
    """``None`` when the column is missing, empty or unreadable."""
    fingerprint: str = Field(min_length=1)
    schema_hash: str | None = Field(default=None, min_length=1)


class MetricCheck(_Result):
    supported: bool


class Capabilities(_Result):
    capabilities: tuple[str, ...] = ()


def infer_goal(profile: TargetProfile | None) -> str | None:
    """Classification or regression from the target's shape; ``None`` if unreadable.

    A numeric target with many distinct values (over 500, or over 20 and over
    0.5% of rows) looks continuous, so regression. Anything else is
    classification. Forecasting needs a time axis, so it is never inferred.
    """
    if profile is None or profile.n_rows == 0:
        return None
    if not profile.numeric:
        return "classification"
    if profile.n_unique > 500 or (
        profile.n_unique > 20 and profile.n_unique / max(profile.n_rows, 1) > 0.005
    ):
        return "regression"
    return "classification"
