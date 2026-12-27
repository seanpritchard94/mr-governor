"""The scorecard: metric-bearing results within one visit, and stagnation over them.

Ported from GOVERNOR's ``_Scorecard`` in ``specialist.py``, unchanged in
behaviour except that it records structured score reports instead of the
``metrics`` field of GOVERNOR's ``ToolResult``, and that the reflection
leaves out GOVERNOR's open findings (the engine renders those, 1.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from governor_data_science.pack.metrics import is_lower_better

__all__ = [
    "REFLECTION_INTERVAL",
    "STAGNATION_HARD_GATE",
    "STAGNATION_HARD_GATE_PAST_PEAK",
    "STAGNATION_TOL",
    "STAGNATION_WINDOW",
    "MetricEntry",
    "Scorecard",
    "is_past_peak",
]

REFLECTION_INTERVAL: Final = 5
"""Inject a reflection after this many metric-bearing calls."""
STAGNATION_WINDOW: Final = 6
STAGNATION_TOL: Final = 0.005
STAGNATION_HARD_GATE: Final = 4
"""Force ``below_threshold`` after this many stagnant reflections with no new best."""
STAGNATION_HARD_GATE_PAST_PEAK: Final = 2
"""The tighter threshold once this visit has failed to catch the all-time peak."""


@dataclass
class MetricEntry:
    tool_name: str
    metrics: dict[str, float]
    call_index: int
    phase: str = ""
    oof_gap_warned: bool = False
    """Set once this entry's OOF/holdout gap was shown, so it is shown once."""


def is_past_peak(
    target_metric: str | None, visit_best: float | None, historic_best: float | None
) -> bool:
    """Whether this visit has failed to reach the all-time peak. ``False`` on any missing input."""
    if not target_metric or visit_best is None or historic_best is None:
        return False
    if is_lower_better(target_metric):
        return visit_best > historic_best
    return visit_best < historic_best


@dataclass
class Scorecard:
    window: int = STAGNATION_WINDOW
    tol: float = STAGNATION_TOL
    entries: list[MetricEntry] = field(default_factory=list)
    consecutive_stagnant_count: int = 0
    _calls_since_reflection: int = 0
    _best_by_metric: dict[str, float] = field(default_factory=dict)

    def record(
        self, tool_name: str, metrics: dict[str, float], call_index: int, phase: str = ""
    ) -> None:
        if not metrics:
            return
        self.entries.append(MetricEntry(tool_name, dict(metrics), call_index, phase))
        self._calls_since_reflection += 1
        beat_best = False
        for name, value in metrics.items():
            prev = self._best_by_metric.get(name)
            if prev is None:
                self._best_by_metric[name] = value
                beat_best = True
            elif is_lower_better(name):
                if value < prev - self.tol:
                    self._best_by_metric[name] = value
                    beat_best = True
            elif value > prev + self.tol:
                self._best_by_metric[name] = value
                beat_best = True
        if beat_best:
            self.consecutive_stagnant_count = 0

    def best_score(self, metric: str) -> float | None:
        return self._best_by_metric.get(metric)

    def best_entry(self, metric: str) -> MetricEntry | None:
        best = self._best_by_metric.get(metric)
        if best is None:
            return None
        return next((e for e in self.entries if e.metrics.get(metric) == best), None)

    def should_reflect(self) -> bool:
        return (
            self._calls_since_reflection >= REFLECTION_INTERVAL
            and len(self.entries) >= REFLECTION_INTERVAL
        )

    def reset_reflection_counter(self) -> None:
        self._calls_since_reflection = 0

    def detect_stagnation(self) -> tuple[bool, str | None]:
        """A flat window, or a window that does not beat the best seen before it."""
        if len(self.entries) < self.window:
            return False, None
        recent = self.entries[-self.window :]
        pre_window = self.entries[: -self.window]
        common = set(recent[0].metrics)
        for entry in recent[1:]:
            common &= set(entry.metrics)
        for key in sorted(common):
            values = [e.metrics[key] for e in recent]
            if max(values) - min(values) <= self.tol:
                return True, key
            pre = [e.metrics[key] for e in pre_window if key in e.metrics]
            if not pre:
                continue
            if is_lower_better(key):
                if min(values) >= min(pre) - self.tol:
                    return True, key
            elif max(values) <= max(pre) + self.tol:
                return True, key
        return False, None

    def _oof_gap_warnings(self) -> list[str]:
        warnings: list[str] = []
        for entry in self.entries:
            if entry.oof_gap_warned:
                continue
            found = []
            for oof_key in entry.metrics:
                key = oof_key.removesuffix("_oof")
                if key == oof_key or key not in entry.metrics:
                    continue
                holdout, oof = entry.metrics[key], entry.metrics[oof_key]
                lower = is_lower_better(key)
                gap = holdout - oof if lower else oof - holdout
                threshold = max(abs(holdout) * 0.005, 0.005) if lower else 0.005
                if gap > threshold:
                    direction = "below" if lower else "above"
                    found.append(
                        f"- {entry.tool_name}: OOF {key}={oof:.4f} is {gap:.4f} {direction} "
                        f"holdout {key}={holdout:.4f}. OOF contamination, not a bad base. "
                        "Trust the holdout number. Do not drop a base because of this."
                    )
            if found:
                warnings.extend(found)
                entry.oof_gap_warned = True
        return warnings

    def format_scorecard(self, last_n: int = 10) -> str:
        return " | ".join(
            f"{e.tool_name}: " + ", ".join(f"{k}={v:.4f}" for k, v in e.metrics.items())
            for e in self.entries[-last_n:]
        )

    def build_reflection(
        self, target_score: float | None = None, target_metric: str | None = None
    ) -> str:
        """The reflection text, escalating with each stagnant reflection.

        Updates :attr:`consecutive_stagnant_count`, which the hard gate reads.
        """
        lines = [f"\n## Scorecard ({len(self.entries)} metric-bearing calls so far)\n"]
        lines.append(self.format_scorecard())
        if target_score is not None and target_metric:
            best_val = self.best_score(target_metric)
            best_entry = self.best_entry(target_metric)
            if best_val is not None and best_entry is not None:
                lower = is_lower_better(target_metric)
                signed_gap = target_score - best_val if lower else best_val - target_score
                comparator = "<=" if lower else ">="
                lines.append(
                    f"\n## Target gap (pre-computed)\n"
                    f"- Target: {target_metric} {comparator} {target_score:.4f}\n"
                    f"- Best so far: {target_metric}={best_val:.4f} "
                    f"from {best_entry.tool_name} in {best_entry.phase or '?'}\n"
                    f"- Signed gap (positive = target met): {signed_gap:+.4f}"
                )
                if signed_gap >= 0:
                    lines.append(
                        f"Target already met: your best {target_metric} is "
                        f"{abs(signed_gap):.4f} {'at/below' if lower else 'at/above'} the target. "
                        "Consider signaling success rather than spending more budget."
                    )
                else:
                    lines.append(
                        f"Target not yet met: your best {target_metric} is "
                        f"{abs(signed_gap):.4f} {'above' if lower else 'below'} the target. "
                        "More work is warranted in this phase."
                    )
        stagnant, key = self.detect_stagnation()
        if stagnant and key is not None:
            self.consecutive_stagnant_count += 1
            tier = self.consecutive_stagnant_count
            best_val = self._best_by_metric.get(key)
            best_entry = self.best_entry(key)
            best_phrase = ""
            if best_val is not None and best_entry is not None:
                best_phrase = (
                    f" Best so far: {key}={best_val:.4f} from "
                    f"{best_entry.tool_name} in phase {best_entry.phase or '?'}."
                )
            if tier == 1:
                lines.append(
                    f"\nStagnation (tier 1): the last {self.window} results show {key} "
                    f"within +/-{self.tol}.{best_phrase} More of the same approach is "
                    "unlikely to move the score."
                )
            elif tier == 2:
                lines.append(
                    f"\nStagnation (tier 2): scores have now plateaued across {tier} "
                    f"reflection windows on {key}.{best_phrase} The features or model "
                    "family likely aren't the right fit. Consider: (a) revert to the "
                    "approach that produced the best score and build on it, (b) reframe "
                    "the problem (binary decomposition of a minority class, rule-mining, "
                    "different target encoding), or (c) signal success if the current "
                    "best is close enough to target."
                )
            else:
                lines.append(
                    f"\nStagnation (tier {tier}): persistent plateau on {key} across "
                    f"{tier} reflection windows.{best_phrase} Further hyperparameter "
                    "tuning is unlikely to help. Either change strategy decisively or "
                    "signal below_threshold to backtrack. A hard gate will force-exit "
                    "this phase if the plateau continues."
                )
        else:
            self.consecutive_stagnant_count = 0
        gaps = self._oof_gap_warnings()
        if gaps:
            lines.append("\n### OOF/holdout gap diagnostic")
            lines.extend(gaps)
        lines.append(
            "\nReflect on the results so far and what you know about the data. "
            "What would most meaningfully move toward the goal? "
            "Consider whether to change strategy rather than continue tuning."
        )
        return "\n".join(lines)
