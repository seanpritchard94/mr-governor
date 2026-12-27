"""What a ds-tools tool function returns.

Ported from GOVERNOR's ``governor_common._types`` (``ToolResult`` and
``ObjectRef``). Two fields are new, so gates read fields rather than text
(plan 1.2, architecture 7.8):

- ``refusal_code``: set when the tool declines to act, such as
  ``stack_models`` refusing a resampled split (:data:`RESAMPLED_SPLIT`).
  The kit puts it in the result's structured content under the core's
  ``refusal_code`` key. A refusal is not an error result, as in GOVERNOR,
  so it does not count toward the consecutive-errors gate.
- ``data``: other structured fields for gates and engine policy.

The server adds the shape of the dataset a tool acted on
(:data:`DATASET_SHAPE_KEY`) itself, so tools need not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from governor_core.types.json import JsonObject

__all__ = [
    "BEST_MODEL_STALE",
    "CV_ON_RESAMPLED",
    "DATASET_SHAPE_KEY",
    "METRICS_KEY",
    "RESAMPLED_SPLIT",
    "RESERVED_SPLIT",
    "ObjectRef",
    "ToolResult",
]

ObjectRef = str
"""A ledger key named by a tool argument (an output name; inputs use the kit's ``LedgerRef``)."""

METRICS_KEY = "metrics"
"""Structured-content key for a tool's metrics (GOVERNOR's ``metrics`` field)."""

DATASET_SHAPE_KEY = "dataset_shape"
"""Structured-content key for ``{"dataset", "rows", "cols"}`` of the dataset a tool acted on."""

RESAMPLED_SPLIT = "stack_on_resampled_split"
"""``stack_models`` refused because the training split came from ``resample`` (L1 OOF leak)."""

CV_ON_RESAMPLED = "cv_on_resampled"
"""A cross-validating tool refused to run on the resampled ``train_data``."""

BEST_MODEL_STALE = "best_model_stale"
"""A tool refused to use ``best_model`` after the dataset changed under it."""

RESERVED_SPLIT = "reserved_split"
"""A tool refused to mutate a reserved split (``train_data`` or ``test_data``)."""


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Value returned by a tool function: a human message, optional metrics and fields."""

    message: str
    metrics: dict[str, float] | None = None
    refusal_code: str | None = None
    data: JsonObject = field(default_factory=dict)
