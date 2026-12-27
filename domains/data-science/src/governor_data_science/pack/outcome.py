"""The DS outcome (``domain_outcome``) and report builder (plan 1.3).

:class:`DsOutcome` holds the DS fields GOVERNOR's ``WorkflowResult`` carried
(``best_config``, ``historic_best_config``, ``target_metric_ever_computed``,
the configured metric, the stale reason, the group column and the metrics),
which ``finalize`` reads from the ds-tools ledger as GOVERNOR's engine did at
the end of ``run()``. The 1.6 span contract maps it to the run span's
``governor.*`` attributes.

The report builder ports ``runner.py``'s summary choices:
:func:`select_best_for_summary`, :func:`detect_suspected_leak`,
:func:`detect_actual_target` and :func:`build_summary`. They read score
reports grouped by phase (from the run's tool-call events) rather than
GOVERNOR's tool logs. Writing ``summary.json`` and ``narrative.md`` into the
run's records is the engine's (1.4) over the ``RunStore`` (1.9).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, JsonValue

from governor_core.events import ToolCalled
from governor_core.types.json import JsonObject
from governor_data_science.pack.metrics import better, is_lower_better
from governor_data_science.pack.progress import FINAL_MODEL, score_reports
from governor_data_science.pack.results import ScoreReport
from governor_data_science.pack.runconfig import RunConfig

__all__ = [
    "LEAK_GAP_THRESHOLD",
    "TRAINING_PHASES",
    "DsOutcome",
    "best_seen_metrics",
    "build_summary",
    "detect_actual_target",
    "detect_suspected_leak",
    "select_best_for_summary",
]

LEAK_GAP_THRESHOLD: Final = 0.05
"""A training-vs-evaluation gap beyond this is treated as a probable leak (5pp)."""
TRAINING_PHASES: Final = frozenset({"Modeling", "Tuning"})
EVALUATION: Final = "Evaluation"


class DsOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metrics: dict[str, float] = {}
    best_config: JsonObject | None = None
    historic_best_config: JsonObject | None = None
    best_model_stale_reason: str | None = None
    target_metric_ever_computed: bool = False
    configured_target_metric: str | None = None
    target_score: float | None = None
    goal: str | None = None
    target_col: str | None = None
    group_col: str | None = None

    @classmethod
    def from_ledger(
        cls,
        *,
        metrics: JsonObject | None,
        best_model_score: JsonValue,
        best_model_metric: JsonValue,
        best_model_stale_reason: str | None,
        best_config: JsonObject | None,
        historic_best_config: JsonObject | None,
        target_metric_ever_computed: bool,
        config: RunConfig | None,
        best_seen: Mapping[str, float] | None = None,
    ) -> DsOutcome:
        """GOVERNOR's end-of-run reads, including the lift of ``best_model``'s score.

        The ledger's ``metrics`` come first; ``best_seen`` (from
        :func:`best_seen_metrics`) fills the metrics they lack, as when Modeling
        ended ``below_threshold`` and Evaluation never ran. When ``best_model`` is not stale
        and its recorded score beats the reported value for its metric, the
        score is lifted, so the metric matches the model ``best_model`` names.
        """
        numbers: dict[str, float] = {}
        if metrics and "error" not in metrics:
            numbers = {
                k: float(v)
                for k, v in metrics.items()
                if isinstance(v, int | float) and not isinstance(v, bool)
            }
        for name, value in (best_seen or {}).items():
            numbers.setdefault(name, value)
        if (
            best_model_stale_reason is None
            and isinstance(best_model_score, int | float)
            and not isinstance(best_model_score, bool)
            and isinstance(best_model_metric, str)
        ):
            score = float(best_model_score)
            current = numbers.get(best_model_metric)
            if current is None or better(score, current, best_model_metric):
                numbers[best_model_metric] = score
        return cls(
            metrics=numbers,
            best_config=best_config,
            historic_best_config=historic_best_config,
            best_model_stale_reason=best_model_stale_reason,
            target_metric_ever_computed=target_metric_ever_computed,
            configured_target_metric=config.metric if config else None,
            target_score=config.target_score if config else None,
            goal=config.goal if config else None,
            target_col=config.target_col if config else None,
            group_col=config.group_col if config else None,
        )


def best_seen_metrics(events: Sequence[ToolCalled]) -> dict[str, float]:
    """The best value each metric reached in any successful scored result, by direction.

    GOVERNOR's ``_aggregate_best_metrics``, over every visit's tool events
    (committed and pruned, as ``FinalizeContext.tool_events`` gives them).
    A non-finite value is skipped, as the progress signal skips it.
    """
    best: dict[str, float] = {}
    for report in score_reports(events):
        for name, value in report.metrics.items():
            if math.isfinite(value):
                _absorb(best, name, value)
    return best


def select_best_for_summary(
    live: JsonObject | None, historic: JsonObject | None
) -> tuple[JsonObject | None, JsonObject | None]:
    """``(chosen, superseded_live)``: the historic peak wins only when it strictly beats live on the same metric."""
    if live is None:
        return None, None
    if historic is None:
        return live, None
    metric = live.get("target_metric")
    if not isinstance(metric, str) or historic.get("target_metric") != metric:
        return live, None
    live_score, historic_score = live.get("target_score"), historic.get("target_score")
    if not isinstance(live_score, int | float) or not isinstance(historic_score, int | float):
        return live, None
    historic_wins = better(float(historic_score), float(live_score), metric)
    return (historic, live) if historic_wins else (live, None)


def _absorb(best: dict[str, float], name: str, value: float) -> None:
    if name not in best:
        best[name] = value
    elif is_lower_better(name):
        best[name] = min(best[name], value)
    else:
        best[name] = max(best[name], value)


def detect_suspected_leak(
    reports_by_phase: Mapping[str, Sequence[ScoreReport]],
) -> JsonObject | None:
    """Flag metrics where the best Modeling/Tuning score beats Evaluation's by more than the threshold.

    ``final_model`` scores are skipped: a refit on all the data scores near
    1.0 and would hide a real leak.
    """
    training: dict[str, float] = {}
    evaluation: dict[str, float] = {}
    for phase, reports in reports_by_phase.items():
        target = (
            training if phase in TRAINING_PHASES else evaluation if phase == EVALUATION else None
        )
        if target is None:
            continue
        for report in reports:
            if report.model == FINAL_MODEL:
                continue
            for name, value in report.metrics.items():
                _absorb(target, name, value)
    flagged: list[JsonValue] = []
    for metric in sorted(set(training) & set(evaluation)):
        train_v, eval_v = training[metric], evaluation[metric]
        gap = eval_v - train_v if is_lower_better(metric) else train_v - eval_v
        if gap > LEAK_GAP_THRESHOLD:
            flagged.append(
                {
                    "metric": metric,
                    "training_best": round(train_v, 6),
                    "evaluation_best": round(eval_v, 6),
                    "gap": round(gap, 6),
                }
            )
    if not flagged:
        return None
    return {
        "message": (
            "Training-phase scores beat the Evaluation-phase score by more than "
            f"{LEAK_GAP_THRESHOLD} on at least one metric. This is the signature of target "
            "leakage (e.g. target_encode or a target-derived feature computed before the "
            "train/test split) or a contaminated test set (e.g. a stale test_data the models "
            "effectively trained on). Review feature engineering steps, especially any encoder "
            "applied to the full dataset, before trusting the reported metric."
        ),
        "threshold": LEAK_GAP_THRESHOLD,
        "flagged_metrics": flagged,
    }


def detect_actual_target(
    reports_by_phase: Mapping[str, Sequence[ScoreReport]], configured: str
) -> str:
    """The target column Modeling actually trained against, else the configured one."""
    for report in reports_by_phase.get("Modeling", ()):
        if report.target_col:
            return report.target_col
    return configured


def build_summary(
    outcome: DsOutcome, reports_by_phase: Mapping[str, Sequence[ScoreReport]]
) -> JsonObject:
    """The DS part of ``summary.json``: metric reporting, the best snapshot and any leak flag."""
    summary: JsonObject = {"target_metric_ever_computed": outcome.target_metric_ever_computed}
    if outcome.target_col:
        summary["target_column"] = detect_actual_target(reports_by_phase, outcome.target_col)
    if outcome.goal:
        summary["goal"] = outcome.goal
    effective = outcome.best_config.get("target_metric") if outcome.best_config else None
    if outcome.configured_target_metric is not None:
        summary["configured_target_metric"] = outcome.configured_target_metric
    if isinstance(effective, str):
        summary["effective_scoring_metric"] = effective
    if outcome.group_col:
        summary["group_col"] = outcome.group_col
    if (
        outcome.configured_target_metric is not None
        and isinstance(effective, str)
        and outcome.configured_target_metric != effective
    ):
        summary["target_metric_fallback"] = {
            "configured": outcome.configured_target_metric,
            "effective": effective,
            "note": (
                "best_model was ranked on the effective metric because the configured target "
                "wasn't producible from the report-metric pipeline. The score in "
                "best.target_score is the effective metric, not the configured one."
            ),
        }
    chosen, superseded = select_best_for_summary(outcome.best_config, outcome.historic_best_config)
    if chosen:
        summary["best"] = chosen
        if superseded is not None:
            summary["best_at_exit"] = superseded
    else:
        summary["metrics"] = dict(outcome.metrics)
    if outcome.best_model_stale_reason:
        summary["best_model_stale_at_exit"] = {
            "reason": outcome.best_model_stale_reason,
            "note": (
                "best_model was flagged stale at workflow exit (feature set drifted after the "
                "fit). The ``best`` block remains authoritative: it was frozen when the "
                "winning fit landed and is unaffected by later drift."
            ),
        }
    leak = detect_suspected_leak(reports_by_phase)
    if leak is not None:
        summary["suspected_leak"] = leak
    return summary
