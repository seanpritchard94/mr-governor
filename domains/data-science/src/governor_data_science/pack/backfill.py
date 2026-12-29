"""GOVERNOR's finished runs as DS memories (plan 4.6, backfill).

``mrg memory import`` sends a GOVERNOR ``results/<run>/`` directory's JSON
files; this reads two of them:

- ``summary.json``: the dataset, target column, goal, termination reason,
  metrics and best model. Its shape changed over GOVERNOR's life, so every
  field is optional and unknown fields are ignored (it is a vendor format to
  this code);
- ``audit.jsonl``: the ``transition`` events, each a phase's trigger and the
  agent's closing reasoning, in order.

From them it builds the facts a run of this pack would have left, in the same
kinds and words where the source has the data (record 0041):

- ``ds.run_outcome``: how the run ended and its best scores;
- ``ds.best_recipe``: the winning model and the recipe's steps, when the
  summary has them (later GOVERNOR versions);
- ``ds.backtrack``: each transition that did not go forward, with its reason;
- ``ds.phase_note``: the agent's closing notes of each forward transition
  (what EDA found, what Cleaning did), which GOVERNOR kept and a run of this
  pack does not yet distill.

Every fact names the source run (``GOVERNOR run <name>``) and carries
``source: governor`` in its evidence. Imported text is model output, so it is
as untrusted as every memory: memory-service redacts and triages it on write.
The scope is not read here: the engine inspects the same data with ds-tools
(preflight, ``memory_scope``), so imported facts land where a new run on that
data recalls.
"""

from __future__ import annotations

import math
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from governor_core.memory_import import (
    MAX_IMPORTED_FACTS,
    HistoryFormatError,
    HistorySource,
    ImportedRun,
    history_run_id,
)
from governor_core.memory_policy import MemoryFact, clip
from governor_core.types.json import JsonObject, JsonValue
from governor_data_science.pack.memory import (
    BACKTRACK,
    PHASE_NOTE,
    backtrack_text,
    best_recipe_fact,
    run_outcome_fact,
)
from governor_data_science.pack.outcome import DsOutcome

__all__ = ["AUDIT_FILE", "ORIGIN", "SUMMARY_FILE", "read_governor_run"]

ORIGIN: Final = "governor"
"""The imported run ids' prefix and the evidence's ``source``."""
SUMMARY_FILE: Final = "summary.json"
AUDIT_FILE: Final = "audit.jsonl"
UNRECORDED: Final = "unrecorded"
"""The termination reason of a source run whose summary does not give one (early GOVERNOR)."""

_SUCCESS: Final = "success"
_NOTE: Final = 1500
"""Characters of a transition's reasoning kept in a phase note."""
_MAX_TRANSITIONS: Final = 40
_MAX_RECIPE_STEPS: Final = 60


class _Vendor(BaseModel):
    """GOVERNOR's files are a foreign format here: unknown fields are ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class _BestModel(_Vendor):
    fit_tool: str | None = None
    fit_params: JsonObject | None = None


class _RecipeStep(_Vendor):
    tool: str | None = None


class _Best(_Vendor):
    metrics: dict[str, JsonValue] = {}
    target_metric: str | None = None
    target_score: float | None = None
    model: _BestModel | None = None
    recipe: list[_RecipeStep] = []


class _Stale(_Vendor):
    reason: str | None = None


class _Summary(_Vendor):
    dataset: str | None = None
    target_column: str = Field(min_length=1)
    goal: str | None = None
    termination_reason: str | None = None
    metrics: dict[str, JsonValue] = {}
    phases_visited: list[str] = []
    configured_target_metric: str | None = None
    best: _Best | None = None
    best_model_stale_at_exit: _Stale | None = None


class _Transition(_Vendor):
    event: str
    from_phase: str = ""
    trigger: str = ""
    reasoning: str = ""


def _floats(values: dict[str, JsonValue]) -> dict[str, float]:
    """The finite numbers among ``values`` (GOVERNOR mixed in per-class tables)."""
    return {
        name: float(value)
        for name, value in values.items()
        if isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    }


def _summary(source: HistorySource) -> _Summary:
    text = source.files.get(SUMMARY_FILE)
    if text is None:
        raise HistoryFormatError(f"no {SUMMARY_FILE}")
    try:
        return _Summary.model_validate_json(text)
    except ValidationError as exc:
        raise HistoryFormatError(
            f"{SUMMARY_FILE} is not a GOVERNOR summary: {exc.errors()[0]['msg']}"
        ) from exc


def _transitions(source: HistorySource) -> list[_Transition]:
    """The audit log's transitions, in order; lines that do not parse are skipped."""
    found: list[_Transition] = []
    for line in source.files.get(AUDIT_FILE, "").splitlines():
        if '"transition"' not in line:
            continue
        try:
            event = _Transition.model_validate_json(line)
        except ValidationError:
            continue
        if event.event == "transition" and event.from_phase and event.trigger:
            found.append(event)
    return found[:_MAX_TRANSITIONS]


def _outcome(summary: _Summary) -> DsOutcome:
    best = summary.best
    metrics = _floats(summary.metrics)
    metric = summary.configured_target_metric or (best.target_metric if best else None)
    if best is not None:
        # The best model's scores win: GOVERNOR's top-level metrics are the last ones computed.
        metrics.update(_floats(best.metrics))
        if metric and metric not in metrics and best.target_score is not None:
            metrics[metric] = best.target_score
    config: JsonObject | None = None
    if best is not None and best.model is not None and best.model.fit_tool:
        config = {"fit_tool": best.model.fit_tool, "fit_params": best.model.fit_params or {}}
        steps: list[JsonValue] = [s.tool for s in best.recipe[:_MAX_RECIPE_STEPS] if s.tool]
        if steps:
            config["recipe"] = steps
    stale = summary.best_model_stale_at_exit
    return DsOutcome(
        metrics=metrics,
        best_config=config,
        best_model_stale_reason=stale.reason if stale else None,
        target_metric_ever_computed=metric is not None and metric in metrics,
        configured_target_metric=metric,
        goal=summary.goal,
        target_col=summary.target_column,
    )


def _phases(transitions: list[_Transition], visited: list[str]) -> list[JsonValue]:
    """``Phase:trigger`` per visit, as a run's own facts have it; the bare phases without an audit."""
    if transitions:
        return [f"{t.from_phase}:{t.trigger}" for t in transitions]
    return list[JsonValue](visited[:_MAX_TRANSITIONS])


def read_governor_run(source: HistorySource) -> ImportedRun:
    """One GOVERNOR results directory as DS facts. Raises ``HistoryFormatError``."""
    summary = _summary(source)
    run_id = history_run_id(ORIGIN, source.name)
    subject = f"GOVERNOR run {source.name}"
    termination = summary.termination_reason or UNRECORDED
    transitions = _transitions(source)
    evidence: JsonObject = {
        "run_id": run_id,
        "source": ORIGIN,
        "source_run": source.name,
        "termination_reason": termination,
        "visits": len(summary.phases_visited),
        "phases": _phases(transitions, summary.phases_visited),
    }
    outcome = _outcome(summary)
    facts: list[MemoryFact] = [
        run_outcome_fact(
            subject,
            goal=summary.goal,
            termination_reason=termination,
            visits=len(summary.phases_visited),
            outcome=outcome,
            evidence=evidence,
        )
    ]
    recipe = best_recipe_fact(subject, termination, outcome, evidence)
    if recipe is not None:
        facts.append(recipe)
    for visit, transition in enumerate(transitions):
        where = f"{subject}, visit {visit}"
        step: JsonObject = {
            "run_id": run_id,
            "source": ORIGIN,
            "source_run": source.name,
            "phase": transition.from_phase,
            "visit": visit,
            "trigger": transition.trigger,
        }
        if transition.trigger != _SUCCESS:
            facts.append(
                MemoryFact(
                    kind=BACKTRACK,
                    content=backtrack_text(
                        transition.from_phase, where, transition.trigger, transition.reasoning
                    ),
                    evidence=step,
                )
            )
        elif transition.reasoning.strip():
            facts.append(
                MemoryFact(
                    kind=PHASE_NOTE,
                    content=(
                        f"In {transition.from_phase} ({where}), the agent's closing notes: "
                        + clip(transition.reasoning.strip(), _NOTE)
                    ),
                    evidence=step,
                )
            )
    parameters: JsonObject = {"target_col": summary.target_column}
    return ImportedRun(
        run_id=run_id,
        dataset=summary.dataset.rstrip("/") if summary.dataset else None,
        parameters=parameters,
        facts=tuple(facts[:MAX_IMPORTED_FACTS]),
    )
