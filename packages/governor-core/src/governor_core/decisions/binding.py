"""The calibration gate: binding a model to a use's question at startup (architecture 7.3, plan 5.4).

Every model that may answer a use (each link of its fallback chain, and its
escalation source) must have a calibration record for the use's question
version, or the service does not start. The record must also still describe
that question (its digest matches the catalog's) and read answers as the
use does (the same :class:`~governor_core.decisions.policy.AdverseReading`).

A use that can block (``DecisionPolicy.can_block``: enforcing, with a deny
among its actions) needs ``calibrated`` records. An advisory or shadow use,
or an enforcing one that only flags, may run on ``provisional`` records, so
its ``DECISION`` spans can supply the calibration data.

:func:`bind_policy` is pure: it reads the catalogs it is given and raises a
:class:`CalibrationGateError` (a ``StartupError``) naming everything wrong at
once, so one start-up shows every missing record.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from governor_core.decisions.calibration import (
    CalibrationCatalog,
    CalibrationRecord,
    CalibrationStatus,
)
from governor_core.decisions.policy import DecisionPolicy, PolicyReadError
from governor_core.errors import StartupError
from governor_core.ports.decisions import Question
from governor_core.questions import QuestionCatalog, UnknownQuestionError, question_digest

__all__ = ["BoundPolicy", "CalibrationGateError", "SourceBinding", "bind_policy"]


class CalibrationGateError(StartupError):
    """A use cannot start: a model it binds has no fitting calibration record."""

    def __init__(self, use: str, problems: Sequence[str]) -> None:
        self.use = use
        self.problems = tuple(problems)
        super().__init__(f"decision use {use!r} cannot start: " + "; ".join(self.problems))


@dataclass(frozen=True, slots=True)
class SourceBinding:
    """A source that may answer a use: its name in the wiring and the exact model it asks."""

    name: str
    model: str


@dataclass(frozen=True, slots=True)
class BoundPolicy:
    """A policy whose question resolved and whose every source has a fitting record."""

    policy: DecisionPolicy
    question: Question
    records: Mapping[str, CalibrationRecord]
    """By source name: each fallback link's record, and the escalation source's."""


def bind_policy(
    policy: DecisionPolicy,
    *,
    questions: QuestionCatalog,
    calibration: CalibrationCatalog,
    sources: Sequence[SourceBinding],
    escalation: SourceBinding | None = None,
) -> BoundPolicy:
    """Check ``policy`` against the catalogs and its sources, or raise :class:`CalibrationGateError`."""
    problems: list[str] = []
    if not sources:
        problems.append("it has no decision source")
    names = [s.name for s in sources]
    if len(set(names)) != len(names):
        problems.append(f"its source names repeat: {names}")
    wanted = policy.escalation.to if policy.escalation is not None else None
    if escalation is None and wanted is not None:
        problems.append(f"it escalates to {wanted!r}, but no escalation source is wired")
    if escalation is not None and escalation.name != wanted:
        problems.append(
            f"an escalation source {escalation.name!r} is wired, but the policy escalates to "
            f"{wanted!r}"
        )
    if escalation is not None:
        clash = next((s for s in sources if s.name == escalation.name), None)
        if clash is not None and clash.model != escalation.model:
            problems.append(
                f"{escalation.name!r} names two models: {clash.model} and {escalation.model}"
            )
    try:
        question = questions.resolve(policy.question)
    except UnknownQuestionError as exc:
        raise CalibrationGateError(policy.use, [*problems, str(exc)]) from None
    try:
        policy.adverse.check(question)
    except PolicyReadError as exc:
        problems.append(str(exc))

    digest = question_digest(question)
    needs = CalibrationStatus.CALIBRATED if policy.can_block else CalibrationStatus.PROVISIONAL
    records: dict[str, CalibrationRecord] = {}
    bound = [*sources, *([escalation] if escalation is not None else [])]
    for source in bound:
        record = calibration.get(policy.question, source.model)
        where = f"{source.name} ({source.model})"
        if record is None:
            problems.append(f"{where} has no calibration record for {policy.question}")
            continue
        if record.question_digest != digest:
            problems.append(
                f"{where}: record {record.id} was fitted on different content "
                f"({record.question_digest}, the catalog has {digest})"
            )
        if record.adverse != policy.adverse:
            problems.append(
                f"{where}: record {record.id} reads answers as {record.adverse.label}, "
                f"the use as {policy.adverse.label}"
            )
        if needs is CalibrationStatus.CALIBRATED and record.status is not needs:
            problems.append(
                f"{where}: the use can block, so record {record.id} must be calibrated, "
                f"not {record.status.value}"
            )
        records[source.name] = record
    if problems:
        raise CalibrationGateError(policy.use, problems)
    return BoundPolicy(policy=policy, question=question, records=MappingProxyType(records))
