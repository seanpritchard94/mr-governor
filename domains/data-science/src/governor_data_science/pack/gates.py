"""The DS phase gates (plan 1.3): the runaway-FE column cap and the scorecard.

Both read structured tool results (:mod:`~governor_data_science.pack.results`),
never message text, and both keep state for one visit, so
``DataSciencePack.phase_gates`` builds new ones for each visit.

- :class:`RunawayFeGate` is GOVERNOR's runaway-FE gate: a FeatureEngineering
  visit that grows the primary dataset by more than :data:`FE_FEATURE_CAP`
  columns exits with ``success``, so Modeling can fit and report feature
  importance. GOVERNOR took the baseline from the ledger summary at phase
  start; here it is the ``previous_shape`` of the visit's first change to the
  primary frame, which is the same frame before the visit changed it.
- :class:`ScorecardGate` is GOVERNOR's scorecard: every
  :data:`~governor_data_science.pack.scorecard.REFLECTION_INTERVAL`
  metric-bearing results it injects a reflection, and in Modeling and Tuning
  it forces ``below_threshold`` after enough stagnant reflections, sooner once
  the visit is past the all-time peak. The **forward redirect** of that exit
  (to the unvisited next phase, held back by the FE-budget guard) needs the
  run's visit history, which a gate does not see, so the engine policy's
  ``on_phase_end`` makes it (see ``policy.py``).

Gate text renders unframed (``Source.GATE``), so it holds only the gate's own
words, numbers, tool names from the pack's catalog and metric names that pass
:data:`METRIC_NAME`; anything else from a result is dropped.
"""

from __future__ import annotations

import re
from typing import ClassVar, Final

from governor_core.hooks import (
    CONTINUE,
    AfterTool,
    BaseGate,
    Exit,
    GateDecision,
    Inject,
    RuntimeCapability,
)
from governor_core.types.messages import Section, Source
from governor_data_science.pack.results import ScoreReport, ShapeChange, parse
from governor_data_science.pack.scorecard import (
    STAGNATION_HARD_GATE,
    STAGNATION_HARD_GATE_PAST_PEAK,
    Scorecard,
    is_past_peak,
)
from governor_data_science.pack.tools import AGENT_TOOLS, bare_name

__all__ = [
    "FE_FEATURE_CAP",
    "FEATURE_ENGINEERING",
    "METRIC_NAME",
    "SCORED_PHASES",
    "RunawayFeGate",
    "ScorecardGate",
]

FE_FEATURE_CAP: Final = 50
"""The most columns one FeatureEngineering visit may add to the primary dataset."""
FEATURE_ENGINEERING: Final = "FeatureEngineering"
SCORED_PHASES: Final = frozenset({"Modeling", "Tuning"})
"""Phases whose product is a score: the hard gate fires only there."""
METRIC_NAME: Final = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")

_KNOWN_TOOLS = frozenset(str(t) for t in AGENT_TOOLS)


class RunawayFeGate(BaseGate):
    emits: ClassVar[frozenset[RuntimeCapability]] = frozenset({RuntimeCapability.FORCED_EXIT})

    def __init__(self, cap: int = FE_FEATURE_CAP) -> None:
        self._cap = cap
        self._baseline: tuple[int, int] | None = None

    @property
    def name(self) -> str:
        return "ds.runaway_fe"

    def after_tool(self, event: AfterTool) -> GateDecision:
        if event.context.phase != FEATURE_ENGINEERING or event.result.is_error:
            return CONTINUE
        change = parse(ShapeChange, event.result.structured_content)
        if change is None or not change.primary:
            return CONTINUE
        if self._baseline is None:
            if change.previous_shape is None:
                # Without the shape before the change, the columns it added are
                # unknown; taking the new shape as the baseline would hide them.
                return CONTINUE
            self._baseline = (change.previous_shape.rows, change.previous_shape.cols)
        rows, cols = self._baseline
        # Only a frame with the baseline's row count is the primary one
        # (GOVERNOR's guard against a secondary table's shape).
        if change.shape.rows != rows:
            return CONTINUE
        delta = change.shape.cols - cols
        if delta <= self._cap:
            return CONTINUE
        return Exit(
            trigger="success",
            reason=(
                f"Forced success: this FE visit added {delta} new columns (baseline {cols} "
                f"-> current {change.shape.cols}), exceeding the per-visit cap of {self._cap}. "
                "Adding more features without ever fitting a model is the runaway-FE "
                "pattern. Modeling can now fit and surface feature_importance; return to "
                "FE on a later cycle informed by that signal."
            ),
        )


class ScorecardGate(BaseGate):
    """Reflections, plus the stagnation hard gate in Modeling and Tuning."""

    def __init__(self) -> None:
        self._card = Scorecard()
        self._target_metric: str | None = None
        self._target_score: float | None = None
        self._historic_best: float | None = None

    @property
    def name(self) -> str:
        return "ds.scorecard"

    @property
    def scorecard(self) -> Scorecard:
        return self._card

    def after_tool(self, event: AfterTool) -> GateDecision:
        if event.result.is_error:
            return CONTINUE
        report = parse(ScoreReport, event.result.structured_content)
        if report is None:
            return CONTINUE
        metrics = {k: v for k, v in report.metrics.items() if METRIC_NAME.fullmatch(k)}
        if not metrics:
            return CONTINUE
        if report.target_metric and METRIC_NAME.fullmatch(report.target_metric):
            self._target_metric = report.target_metric
        if report.target_score is not None:
            self._target_score = report.target_score
        if report.historic_best is not None:
            self._historic_best = report.historic_best
        tool = event.call.name if event.call.name in _KNOWN_TOOLS else "a tool"
        self._card.record(bare_name(tool), metrics, event.context.tool_calls, event.context.phase)
        if not self._card.should_reflect():
            return CONTINUE

        reflection = self._card.build_reflection(self._target_score, self._target_metric)
        self._card.reset_reflection_counter()
        visit_best = self._card.best_score(self._target_metric) if self._target_metric else None
        past_peak = is_past_peak(self._target_metric, visit_best, self._historic_best)
        threshold = STAGNATION_HARD_GATE_PAST_PEAK if past_peak else STAGNATION_HARD_GATE
        count = self._card.consecutive_stagnant_count
        if (
            count >= threshold
            and event.context.phase in SCORED_PHASES
            and "below_threshold" in event.context.triggers
        ):
            if past_peak:
                reason = (
                    f"Scorecard hard gate (past-peak): {count} consecutive stagnant "
                    f"reflections after the all-time peak ({self._target_metric}="
                    f"{self._historic_best:.4f}) was already set in a prior phase visit. "
                    f"This visit's best ({visit_best:.4f}) did not catch it. Exiting early "
                    "to preserve budget."
                )
            else:
                reason = (
                    f"Scorecard hard gate: {count} consecutive stagnant reflection windows "
                    "with no new best. Forcing below_threshold to avoid draining budget on "
                    "a stuck run."
                )
            return Exit(trigger="below_threshold", reason=reason)
        return Inject(sections=(Section(text=reflection, source=Source.GATE, key="ds.scorecard"),))
