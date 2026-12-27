"""The data-science run-span attributes (span contract, plan 1.6).

Ported from the data-science half of GOVERNOR's
``runner._workflow_result_attributes``. The core writes the generic run
outcome (:func:`governor_core.telemetry.run_end_attributes`); this maps the
pack's ``domain_outcome`` to the attributes its Phoenix eval definitions
read (``evals/phoenix/``): ``workflow-outcome`` and
``workflow-best-model-stale``.

It reads only ``target_score``, ``configured_target_metric``,
``target_metric_ever_computed``, ``best_model_stale_reason`` and
``metrics`` and ignores the rest of the outcome, so the outcome builder (plan 1.3) owns the outcome's shape and
need only keep these names.
"""

from __future__ import annotations

from collections.abc import Mapping

from governor_core.types.json import JsonObject, JsonValue

__all__ = ["DsOutcomeTelemetry", "RunAttr"]


class RunAttr:
    """Data-science attribute keys on the run span."""

    TARGET_SCORE = "governor.target_score"
    CONFIGURED_TARGET_METRIC = "governor.configured_target_metric"
    TARGET_METRIC_EVER_COMPUTED = "governor.target_metric_ever_computed"
    BEST_MODEL_STALE_REASON = "governor.best_model_stale_reason"
    METRIC_PREFIX = "governor.metric."
    """One ``governor.metric.<name>`` per numeric metric (the best-seen value)."""


def _number(value: JsonValue) -> float | int | None:
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


def _text(value: JsonValue) -> str | None:
    return value if isinstance(value, str) else None


def _flag(value: JsonValue) -> bool | None:
    return value if isinstance(value, bool) else None


class DsOutcomeTelemetry:
    """The pack's :class:`~governor_core.telemetry.OutcomeTelemetry`.

    A field of the wrong type is left out rather than raised on, because
    observability fails open: a malformed outcome must not stop the run
    span closing.
    """

    def run_span_attributes(self, domain_outcome: JsonObject) -> Mapping[str, JsonValue]:
        get = domain_outcome.get
        attributes: dict[str, JsonValue] = {
            RunAttr.TARGET_SCORE: _number(get("target_score")),
            RunAttr.CONFIGURED_TARGET_METRIC: _text(get("configured_target_metric")),
            RunAttr.TARGET_METRIC_EVER_COMPUTED: _flag(get("target_metric_ever_computed")),
            # Omitted when the best model is current: the evaluator reads its
            # absence on a finished run as "current".
            RunAttr.BEST_MODEL_STALE_REASON: _text(get("best_model_stale_reason")),
        }
        metrics = get("metrics")
        if isinstance(metrics, dict):
            for name, value in metrics.items():
                attributes[RunAttr.METRIC_PREFIX + name] = _number(value)
        return {k: v for k, v in attributes.items() if v is not None}
