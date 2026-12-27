"""The structured content the pack reads from ds-tools results (architecture 7.8).

Gates and the engine policy read fields, never message text. ds-tools (plan
1.2) returns these fields as MCP structured content, job results included
(open finding 12). Every model parses with ``extra="ignore"``, so a tool may
add fields freely; a result that lacks a field simply carries no signal.

Fields, by kind of result:

- **Scores** (fits, searches, ensembles, ``calc_metrics``): ``metrics`` maps
  metric names to numbers; ``target_metric`` and ``target_score`` are the
  run's configured metric and target (from the seeded configuration);
  ``historic_best`` is the all-time best score on the target metric
  (GOVERNOR's ``_historic_best_config.target_score``); ``model`` names the
  ledger key that was scored and ``target_col`` the column it predicts.
- **Shape changes** (tools that mutate a dataset): ``shape`` and
  ``previous_shape`` as ``{"rows", "cols"}``, and ``primary`` when the
  dataset is the run's primary training frame.
- **Refusals**: ``refusal: {"code": ...}``. The resample rule keys on
  :data:`REFUSAL_STACK_ON_RESAMPLED`, which ``stack_models`` returns from
  GOVERNOR's ``reject_stack_if_resampled`` (open finding 11).
- **Dataset listings** (``list_datasets``): ``datasets`` as a list of
  ``{"name", "rows", "cols"}``.
"""

from __future__ import annotations

from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from governor_core.types.json import JsonObject

__all__ = [
    "REFUSAL_STACK_ON_RESAMPLED",
    "DatasetInfo",
    "DatasetListing",
    "Refusal",
    "ScoreReport",
    "Shape",
    "ShapeChange",
    "parse",
    "refusal_code",
]

REFUSAL_STACK_ON_RESAMPLED: Final = "stack_on_resampled_split"
"""``stack_models`` refused because the training split came from ``resample``."""


class _Vendorish(BaseModel):
    # Results are another service's output: new fields must not break parsing.
    model_config = ConfigDict(extra="ignore", frozen=True)


class Shape(_Vendorish):
    rows: int = Field(ge=0)
    cols: int = Field(ge=0)


class ShapeChange(_Vendorish):
    shape: Shape
    previous_shape: Shape | None = None
    primary: bool = False


class Refusal(_Vendorish):
    code: str = Field(min_length=1)


class _RefusalHolder(_Vendorish):
    refusal: Refusal


class ScoreReport(_Vendorish):
    metrics: dict[str, float] = Field(min_length=1)
    target_metric: str | None = None
    target_score: float | None = None
    historic_best: float | None = None
    model: str | None = None
    target_col: str | None = None


class DatasetInfo(_Vendorish):
    name: str
    rows: int = Field(ge=0)
    cols: int = Field(ge=0)


class DatasetListing(_Vendorish):
    datasets: tuple[DatasetInfo, ...]


def parse[M: BaseModel](model: type[M], content: JsonObject | None) -> M | None:
    """``content`` as ``model``, or ``None`` if it is absent or does not fit."""
    if content is None:
        return None
    try:
        return model.model_validate(content)
    except ValidationError:
        return None


def refusal_code(content: JsonObject | None) -> str | None:
    holder = parse(_RefusalHolder, content)
    return holder.refusal.code if holder else None
