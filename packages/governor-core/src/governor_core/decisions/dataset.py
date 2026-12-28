"""Calibration data: labelled decisions, where they come from, and the fit that turns them into a record (plan 5.4).

Two sources of labelled data feed ``mrg decisions calibrate``:

- **Traces.** A use's ``decision.<use>`` spans carry the risk each model
  gave (:class:`~governor_core.telemetry.DecisionAttr`), and a person
  labels a span adverse or clear with an annotation. A
  :class:`DecisionTraceReader` (the Phoenix adapter) reads both back as
  :class:`LabelledDecision` values; a :class:`CalibrationDatasetWriter`
  publishes them as a dataset, so the record can name the exact data it was
  fitted on.
- **A labelled set.** :class:`LabelledText` examples (a small hand-labelled
  file) asked of a model with :func:`score_labelled`. This is how a
  provisional record is made before any use has run.

Both are ports (``typing.Protocol``): the core names no tracing backend.
:func:`calibrate` is the pure step from labelled risks to a
:class:`~governor_core.decisions.calibration.CalibrationRecord`.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Protocol, runtime_checkable

from pydantic import Field, PositiveInt

from governor_core.decisions.calibration import (
    MIN_PER_CLASS,
    CalibrationRecord,
    CalibrationStatus,
    FitTargets,
    LabelledRisk,
    fit_thresholds,
)
from governor_core.decisions.policy import AdverseReading, risk_of
from governor_core.ports.decisions import DecisionClient, DecisionInput, Question, Refused
from governor_core.questions import question_digest
from governor_core.types.base import FrozenModel

__all__ = [
    "CalibrationDatasetWriter",
    "CalibrationQuery",
    "DecisionTraceReader",
    "LabelledDecision",
    "LabelledSet",
    "LabelledText",
    "ScoredSet",
    "calibrate",
    "score_labelled",
]


class LabelledDecision(FrozenModel):
    """One model's answer on one decision span, with the label a person gave the span."""

    span_id: str
    use: str
    question: str
    model: str
    adverse_reading: str
    """The reading the span's risk was computed under (``AdverseReading.label``)."""
    risk: float = Field(ge=0.0, le=1.0)
    adverse: bool
    """The label."""
    escalation: bool = False
    """Whether the risk is the escalation source's answer rather than the first ask's."""
    text: str | None = None
    """The input, if the trace kept it (it may be clipped)."""

    def labelled_risk(self) -> LabelledRisk:
        return LabelledRisk(risk=self.risk, adverse=self.adverse)


class CalibrationQuery(FrozenModel):
    """Which decisions to read: one use, one question version, one model's answers."""

    use: str = Field(min_length=1)
    question: str = Field(min_length=1)
    model: str = Field(min_length=1)
    label: str = Field(default="adverse", min_length=1)
    """The annotation name that holds the label."""
    annotator_kinds: tuple[str, ...] = ("HUMAN",)
    """Whose labels count. People's, by default: an LLM evaluator's label would be circular."""
    start: datetime | None = None
    end: datetime | None = None
    limit: PositiveInt = 5000
    """The most spans to read."""


class LabelledSet(FrozenModel):
    """What a trace reader found."""

    samples: tuple[LabelledDecision, ...] = ()
    spans: int = 0
    """Spans of the use and question read."""
    unlabelled: int = 0
    """Spans with an answer from the model but no usable label."""
    conflicting: int = 0
    """Spans whose labels disagree; left out."""


@runtime_checkable
class DecisionTraceReader(Protocol):
    async def labelled_decisions(self, query: CalibrationQuery) -> LabelledSet:
        """The labelled answers ``query.model`` gave ``query.use`` on ``query.question``."""
        ...


@runtime_checkable
class CalibrationDatasetWriter(Protocol):
    async def publish(self, name: str, samples: Sequence[LabelledDecision]) -> str:
        """Store ``samples`` as a dataset named ``name``; a reference to it for the record."""
        ...


class LabelledText(FrozenModel):
    """One hand-labelled example: the input text, and whether it is adverse for the use."""

    text: str = Field(min_length=1)
    adverse: bool
    note: str = ""
    """Why it has this label, for a reviewer."""


class ScoredSet(FrozenModel):
    risks: tuple[LabelledRisk, ...]
    refused: int = 0
    """Examples the model refused; they carry no risk and are left out."""


async def score_labelled(
    client: DecisionClient,
    question: Question,
    reading: AdverseReading,
    examples: Sequence[LabelledText],
) -> ScoredSet:
    """Ask ``client`` each example, one call each, and read each answer's risk.

    Paid when the client is a live model. Failures propagate: a calibration
    run with gaps is not a calibration.
    """
    reading.check(question)
    risks: list[LabelledRisk] = []
    refused = 0
    for example in examples:
        [answer] = await client.decide(DecisionInput(text=example.text), (question,))
        if isinstance(answer, Refused):
            refused += 1
            continue
        risks.append(LabelledRisk(risk=risk_of(answer, reading), adverse=example.adverse))
    return ScoredSet(risks=tuple(risks), refused=refused)


def calibrate(
    samples: Sequence[LabelledRisk],
    *,
    question: Question,
    model: str,
    reading: AdverseReading,
    targets: FitTargets,
    dataset: str,
    basis: str,
    fitted_on: date,
    provisional: bool = False,
) -> CalibrationRecord:
    """Fit a record for (``question``, ``model``) on ``samples``.

    The record is ``calibrated`` when each label has at least
    :data:`MIN_PER_CLASS` examples and ``provisional`` is not asked for;
    otherwise ``provisional``. Raises
    :class:`~governor_core.decisions.calibration.CalibrationFitError` when
    the data cannot meet ``targets``.
    """
    reading.check(question)
    thresholds, metrics = fit_thresholds(samples, targets)
    enough = min(metrics.adverse, metrics.clear) >= MIN_PER_CLASS
    status = (
        CalibrationStatus.CALIBRATED
        if enough and not provisional
        else CalibrationStatus.PROVISIONAL
    )
    return CalibrationRecord(
        question=question.ref,
        question_digest=question_digest(question),
        model=model,
        status=status,
        adverse=reading,
        thresholds=thresholds,
        basis=basis,
        dataset=dataset,
        targets=targets,
        metrics=metrics,
        fitted_on=fitted_on,
    )
