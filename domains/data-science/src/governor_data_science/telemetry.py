"""The data-science run-span attributes (span contract, plan 1.6).

Ported from the data-science half of GOVERNOR's
``runner._workflow_result_attributes``. The core writes the generic run
outcome (:func:`governor_core.telemetry.run_end_attributes`); this maps the
pack's ``domain_outcome`` to the attributes its Phoenix eval definitions
read (``evals/phoenix/``): ``workflow-outcome`` and
``workflow-best-model-stale``.

It reads only the fields of :class:`DsOutcomeFields` and ignores the rest of
the outcome, so the outcome builder (plan 1.3) owns the outcome's shape and
need only keep these names.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from governor_core.types.json import JsonObject, JsonValue

__all__ = ["DsOutcomeFields", "DsOutcomeTelemetry", "RunAttr"]


class RunAttr:
    """Data-science attribute keys on the run span."""

    TARGET_SCORE = "governor.target_score"
    CONFIGURED_TARGET_METRIC = "governor.configured_target_metric"
    TARGET_METRIC_EVER_COMPUTED = "governor.target_metric_ever_computed"
    BEST_MODEL_STALE_REASON = "governor.best_model_stale_reason"
    METRIC_PREFIX = "governor.metric."
    """One ``governor.metric.<name>`` per numeric metric (the best-seen value)."""


class DsOutcomeFields(BaseModel):
    """The ``domain_outcome`` fields the run span carries."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    target_score: float | None = None
    configured_target_metric: str | None = None
    target_metric_ever_computed: bool | None = None
    best_model_stale_reason: str | None = None
    metrics: dict[str, JsonValue] = Field(default_factory=dict)


class DsOutcomeTelemetry:
    """The pack's :class:`~governor_core.telemetry.OutcomeTelemetry`."""

    def run_span_attributes(self, domain_outcome: JsonObject) -> Mapping[str, JsonValue]:
        fields = DsOutcomeFields.model_validate(domain_outcome)
        attributes: dict[str, JsonValue] = {
            RunAttr.TARGET_SCORE: fields.target_score,
            RunAttr.CONFIGURED_TARGET_METRIC: fields.configured_target_metric,
            RunAttr.TARGET_METRIC_EVER_COMPUTED: fields.target_metric_ever_computed,
            # Omitted when the best model is current: the evaluator reads its
            # absence on a finished run as "current".
            RunAttr.BEST_MODEL_STALE_REASON: fields.best_model_stale_reason,
        }
        for name, value in fields.metrics.items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                attributes[RunAttr.METRIC_PREFIX + name] = value
        return {k: v for k, v in attributes.items() if v is not None}
