"""The DS progress signal: the best target-metric score a visit's results report.

Replaces the metric names hard-coded in GOVERNOR's ``specialist.py``,
``engine.py`` and ``runner.py``. The target metric comes from each score
report's ``target_metric`` (ds-tools reads it from the seeded configuration),
and its direction from :func:`~governor_data_science.pack.metrics.is_lower_better`.
Scores of ``final_model`` are skipped: ``train_final_model`` refits on all
the data, so its score is a memorization check (as GOVERNOR's leak check
skips it).
"""

from __future__ import annotations

from collections.abc import Sequence

from governor_core.events import ToolCalled
from governor_core.progress import Progress
from governor_data_science.pack.metrics import best_of, is_lower_better
from governor_data_science.pack.results import ScoreReport, parse

__all__ = ["FINAL_MODEL", "DsProgressSignal", "score_reports"]

FINAL_MODEL = "final_model"


def score_reports(events: Sequence[ToolCalled]) -> list[ScoreReport]:
    """The score reports of the successful calls, in order."""
    reports = []
    for event in events:
        if event.is_error:
            continue
        report = parse(ScoreReport, event.structured_content)
        if report is not None:
            reports.append(report)
    return reports


class DsProgressSignal:
    def measure(self, events: Sequence[ToolCalled]) -> Progress | None:
        values: list[float] = []
        metric: str | None = None
        for report in score_reports(events):
            if report.model == FINAL_MODEL or not report.target_metric:
                continue
            value = report.metrics.get(report.target_metric)
            if value is None:
                continue
            metric = metric or report.target_metric
            if report.target_metric == metric:
                values.append(value)
        if metric is None:
            return None
        best = best_of(values, metric)
        if best is None:
            return None
        return Progress(metric=metric, score=best, higher_is_better=not is_lower_better(metric))
