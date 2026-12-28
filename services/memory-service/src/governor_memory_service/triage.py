"""Memory triage: is a write durable and specific? Store it or drop it (architecture 7.3 and 7.5, plan 5.6).

After redaction (G5's first step) and, from 6.5, after G5's classifier,
memory-service asks the core's ``memory.durable-specific@v1`` question of
the redacted content, once per write, through one
:class:`~governor_core.decisions.DecisionUse` (one question per use). The
policy (:func:`triage_policy`) reads a low probability as adverse
(``when: false``) and acts:

- **clear** (durable and specific): store;
- **adverse**: drop (``deny``), so the write succeeds without storing and
  the engine's outbox does not retry it;
- **uncertain** or **refused**: escalate to the LLM judge when one is wired,
  else flag; an escalation that settles nothing flags;
- **unavailable** (no source answered): an enforcing use fails closed, so the
  write is an error and the outbox retries it later (architecture 7.3's
  table); an advisory or shadow use stores, as its mode promises.

A flag stores the item and marks the tool result and the decision span.
**The mode applies last**: ``advisory`` (the default) turns a drop into a
flag, ``shadow`` stores everything, and only ``enforce`` drops. Enforce
needs calibrated records for every source, which the calibration gate checks
at start-up: on the core's provisional records it refuses to start, so
nothing is dropped until real labelled spans have calibrated the question.

**The input text is the redacted content alone**, the form the core's
provisional records were fitted on (``memory.durable-specific@v1.jsonl``):
no kind, evidence or scope.
"""

from __future__ import annotations

from typing import Final, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from governor_core.composition import Resolver
from governor_core.decisions import (
    Action,
    AdverseReading,
    DecisionMode,
    DecisionPolicy,
    DecisionResult,
    DecisionSourceSettings,
    DecisionUse,
    Escalation,
    build_decision_sources,
    calibration_catalog,
)
from governor_core.fail_mode import FailMode
from governor_core.ports.decisions import DecisionClient, DecisionInput
from governor_core.ports.monitor import Monitor
from governor_core.questions import core_question_catalog
from governor_core.registry import Registry

__all__ = [
    "TRIAGE_QUESTION",
    "TRIAGE_USE",
    "Triage",
    "TriageSettings",
    "build_triage",
    "triage_policy",
]

TRIAGE_USE: Final = "memory-triage"
"""The use's name: its span is ``decision.memory-triage``."""
TRIAGE_QUESTION: Final = "memory.durable-specific@v1"


@runtime_checkable
class Triage(Protocol):
    """What the tools need: one decision per write. :class:`DecisionUse` is one."""

    async def decide(self, input: DecisionInput) -> DecisionResult: ...


class TriageSettings(BaseModel):
    """Memory triage's sources, escalation, mode and calibration records.

    ``sources`` are asked in order (the decision model, then the LLM judge);
    ``escalation`` is where an uncertain or refused answer goes, a plain
    client. Every source and the escalation need a calibration record for
    ``memory.durable-specific@v1``: the core's, plus any in
    ``calibration_dir``, which may add records but not redefine one.
    ``mode: enforce`` drops items, and needs calibrated records.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: tuple[DecisionSourceSettings, ...] = Field(min_length=1)
    escalation: DecisionSourceSettings | None = None
    mode: DecisionMode = DecisionMode.ADVISORY
    calibration_dir: str | None = Field(default=None, min_length=1)


def triage_policy(mode: DecisionMode, *, escalate_to: str | None) -> DecisionPolicy:
    """The triage policy: drop the adverse, keep (flagged) whatever stays unsettled."""
    unsettled = Action.ESCALATE if escalate_to is not None else Action.FLAG
    return DecisionPolicy(
        use=TRIAGE_USE,
        question=TRIAGE_QUESTION,
        mode=mode,
        adverse=AdverseReading(when=False),
        on_adverse=Action.DENY,
        on_uncertain=unsettled,
        on_refusal=unsettled,
        # Reached only by a use that cannot block (advisory, shadow): an
        # enforcing one fails closed and the write is an error instead.
        on_unavailable=Action.PROCEED,
        escalation=(
            Escalation(to=escalate_to, unresolved=Action.FLAG) if escalate_to is not None else None
        ),
    )


def build_triage(
    settings: TriageSettings,
    adapters: Resolver,
    registry: Registry[DecisionClient],
    monitor: Monitor,
) -> DecisionUse:
    """The triage use, with the calibration gate run now, so a missing record stops start-up."""
    sources, escalation = build_decision_sources(
        settings.sources, settings.escalation, adapters, registry, monitor
    )
    return DecisionUse(
        triage_policy(
            settings.mode, escalate_to=escalation.name if escalation is not None else None
        ),
        sources=sources,
        fail_mode=FailMode.CLOSED,
        questions=core_question_catalog(),
        calibration=calibration_catalog(settings.calibration_dir),
        escalation=escalation,
        monitor=monitor,
    )
