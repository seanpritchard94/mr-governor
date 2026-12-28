"""``DecisionPolicy``: turning a decision model's probabilities into an action (architecture 7.3, plan 5.4).

agentgateway deliberately does not turn a probability into allow or deny,
and callers must not do it inline either. Each use (the transition check,
memory triage, a guard) has one policy (Strategy), and this module is pure:
it reads an answer, compares it with the calibrated thresholds and names an
action. Asking the model, escalating and recording the span are
:class:`~governor_core.decisions.use.DecisionUse`'s job.

**Reading an answer.** A policy reads every answer as one number, the
*risk*: the probability of the adverse outcome. :class:`AdverseReading` says
which outcome that is: for a predicate, whether the condition being true or
false is adverse (``transition.justified`` is adverse when false); for a
choice or score question, which options are adverse (``unsupported`` and
``weak``). The risk is compared with the calibration record's
:class:`Thresholds`:

- ``risk >= upper``: :attr:`Outcome.ADVERSE`;
- ``risk < lower``: :attr:`Outcome.CLEAR`;
- in between: :attr:`Outcome.UNCERTAIN`, the uncertain band.

A :class:`~governor_core.ports.decisions.Refused` answer is
:attr:`Outcome.REFUSED`, unless a fail-open chain stood it in because no
source could answer (``is_fail_open``), which is :attr:`Outcome.UNAVAILABLE`:
a stand-in takes the use's action when unavailable, never its action on
refusal (review queue, 5.2 item 2).

**Actions.** A policy maps each outcome to an :class:`Action`. ``escalate``
asks the use's escalation source (the LLM judge, which gives a rationale and
has its own calibration record); whatever the escalation cannot settle takes
``escalation.unresolved``; an adverse answer, first or escalated, takes
``on_adverse`` (deny or flag). Decisions never grant (principle 3): the actions
are proceed, flag, deny and escalate, and a use runs only on what the role
policy already allows.

**Mode.** The mode applies last, to the action: ``enforce`` acts as named;
``advisory`` turns a deny into a flag; ``shadow`` records what it would have
done and proceeds. Only an enforcing use with a deny anywhere in its actions
can block (:attr:`DecisionPolicy.can_block`), and only such a use needs a
calibrated record at startup; advisory and shadow uses may run on a
provisional one (:mod:`governor_core.decisions.binding`).
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Final, Self

from pydantic import Field, model_validator

from governor_core.decorators.fallback import is_fail_open
from governor_core.ports.decisions import (
    Answer,
    Distribution,
    Probability,
    Question,
    QuestionKind,
    Refused,
)
from governor_core.types.base import FrozenModel

__all__ = [
    "Action",
    "AdverseReading",
    "DecisionMode",
    "DecisionPolicy",
    "Escalation",
    "Outcome",
    "PolicyReadError",
    "Reading",
    "Thresholds",
    "apply_mode",
    "outcome_of",
    "read_answer",
    "risk_of",
]


class DecisionMode(StrEnum):
    ENFORCE = "enforce"
    """The action stands: a deny blocks."""
    ADVISORY = "advisory"
    """A deny becomes a flag: the use marks what it found and blocks nothing."""
    SHADOW = "shadow"
    """Every action becomes proceed; the span records what it would have done."""


class Outcome(StrEnum):
    CLEAR = "clear"
    """The risk is below the uncertain band."""
    UNCERTAIN = "uncertain"
    """The risk is in the uncertain band."""
    ADVERSE = "adverse"
    """The risk is at or above the band's upper threshold."""
    REFUSED = "refused"
    """The model declined to answer (a :class:`Refused` inside a reply)."""
    UNAVAILABLE = "unavailable"
    """No source could answer and the chain fails open (a fail-open stand-in)."""


class Action(StrEnum):
    PROCEED = "proceed"
    FLAG = "flag"
    """Proceed, marking the span (and the caller's record) with what was found."""
    DENY = "deny"
    ESCALATE = "escalate"
    """Ask the escalation source (the LLM judge) and act on its answer."""


_FINAL_ACTIONS: Final = frozenset({Action.PROCEED, Action.FLAG, Action.DENY})


class PolicyReadError(ValueError):
    """An answer does not fit the question or the reading (a wiring bug, not a model fault)."""


class AdverseReading(FrozenModel):
    """Which outcome of a question is adverse, so an answer reads as one risk.

    For a predicate, ``when`` is the condition's value that is adverse
    (``when: false`` for ``transition.justified``). For a choice or score
    question, ``options`` are the adverse options; the risk is the sum of
    their probabilities.
    """

    when: bool | None = None
    options: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _one_form(self) -> Self:
        if (self.when is None) == (not self.options):
            raise ValueError("an adverse reading names either `when` (predicate) or `options`")
        if len(set(self.options)) != len(self.options):
            raise ValueError("adverse options must be distinct")
        return self

    def check(self, question: Question) -> None:
        """Raise :class:`PolicyReadError` unless this reading fits ``question``."""
        if question.kind is QuestionKind.PREDICATE:
            if self.when is None:
                raise PolicyReadError(f"{question.ref} is a predicate: read it with `when`")
            return
        if self.when is not None:
            raise PolicyReadError(
                f"{question.ref} is a {question.kind.value} question: read it with `options`"
            )
        unknown = sorted(set(self.options) - set(question.options))
        if unknown:
            raise PolicyReadError(f"{question.ref} offers no options {unknown}")
        if set(self.options) == set(question.options):
            raise PolicyReadError(f"{question.ref}: every option cannot be adverse")

    @property
    def label(self) -> str:
        """``when:false`` or ``options:unsupported,weak``: how spans and records name it."""
        if self.when is not None:
            return f"when:{str(self.when).lower()}"
        return "options:" + ",".join(self.options)

    @classmethod
    def from_label(cls, label: str) -> AdverseReading:
        """The reading a :attr:`label` names. Raises :class:`ValueError` for anything else."""
        form, sep, value = label.partition(":")
        if not sep or not value:
            raise ValueError(f"not an adverse reading: {label!r}")
        if form == "when" and value in ("true", "false"):
            return cls(when=value == "true")
        if form == "options":
            return cls(options=tuple(value.split(",")))
        raise ValueError(f"not an adverse reading: {label!r}")


class Thresholds(FrozenModel):
    """The calibrated band on the risk: adverse at or above ``upper``, clear below ``lower``."""

    lower: float = Field(ge=0.0, le=1.0)
    upper: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.lower > self.upper:
            raise ValueError("the lower threshold is above the upper one")
        return self


class Escalation(FrozenModel):
    """Where ``escalate`` goes, and what a still unsettled escalation does.

    ``to`` names the use's escalation source in its wiring (``llm-judge``).
    ``unresolved`` applies when the escalation's own answer is uncertain,
    refused or unavailable, or would escalate again.
    """

    to: str = Field(min_length=1)
    unresolved: Action

    @model_validator(mode="after")
    def _final(self) -> Self:
        if self.unresolved not in _FINAL_ACTIONS:
            raise ValueError("an escalation's unresolved action cannot escalate again")
        return self


class DecisionPolicy(FrozenModel):
    """One use's policy: its question, how to read the answer, what to do, and its mode.

    The thresholds are not here: they belong to the calibration record for
    the (question version, model) pair that answered, so a different model's
    probabilities are never read against another's thresholds.
    """

    use: str = Field(pattern=r"^[a-z][a-z0-9_.-]*$")
    question: str = Field(pattern=r"^[a-z][a-z0-9_.-]*@v[1-9][0-9]*$")
    """The question version, ``name@v<version>``."""
    mode: DecisionMode
    adverse: AdverseReading
    on_adverse: Action
    on_uncertain: Action
    on_refusal: Action
    on_unavailable: Action
    """When no source could answer: a fail-open use, or a fail-closed one that cannot block
    (``can_block``). A fail-closed use that can block raises instead."""
    escalation: Escalation | None = None

    @model_validator(mode="after")
    def _actions(self) -> Self:
        if self.on_adverse not in (Action.DENY, Action.FLAG):
            raise ValueError("on_adverse must deny or flag")
        if self.on_unavailable not in _FINAL_ACTIONS:
            raise ValueError("on_unavailable cannot escalate: no source could answer")
        escalates = Action.ESCALATE in self._first_actions()
        if escalates and self.escalation is None:
            raise ValueError("a policy that escalates needs an `escalation`")
        if not escalates and self.escalation is not None:
            raise ValueError("`escalation` is set but no action escalates")
        return self

    def _first_actions(self) -> tuple[Action, ...]:
        return (self.on_adverse, self.on_uncertain, self.on_refusal, self.on_unavailable)

    @property
    def can_block(self) -> bool:
        """Whether this use can deny anything: enforcing, with a deny among its actions."""
        if self.mode is not DecisionMode.ENFORCE:
            return False
        actions = set(self._first_actions())
        if self.escalation is not None:
            actions.add(self.escalation.unresolved)
        return Action.DENY in actions

    @property
    def escalation_can_deny(self) -> bool:
        """Whether an escalation's answer can end in a deny: enforcing, and adverse or unresolved denies."""
        if self.mode is not DecisionMode.ENFORCE or self.escalation is None:
            return False
        return Action.DENY in (self.on_adverse, self.escalation.unresolved)

    def action_for(self, outcome: Outcome, *, escalated: bool = False) -> Action:
        """The action for ``outcome``, before the mode.

        For an escalation's answer (``escalated``), a clear answer proceeds,
        an adverse one takes ``on_adverse``, and anything else (uncertain,
        refused, unavailable) takes ``escalation.unresolved``, so the result
        never escalates twice.
        """
        if outcome is Outcome.CLEAR:
            return Action.PROCEED
        if outcome is Outcome.ADVERSE:
            return self.on_adverse
        if escalated:
            if self.escalation is None:
                raise ValueError("no escalation to settle")
            return self.escalation.unresolved
        return {
            Outcome.UNCERTAIN: self.on_uncertain,
            Outcome.REFUSED: self.on_refusal,
            Outcome.UNAVAILABLE: self.on_unavailable,
        }[outcome]


def risk_of(answer: Probability | Distribution, reading: AdverseReading) -> float:
    """The adverse probability ``answer`` gives, under ``reading``."""
    if isinstance(answer, Probability):
        if reading.when is None:
            raise PolicyReadError(f"{answer.question}: a probability needs a `when` reading")
        return answer.p if reading.when else 1.0 - answer.p
    if not reading.options:
        raise PolicyReadError(f"{answer.question}: a distribution needs an `options` reading")
    missing = sorted(set(reading.options) - set(answer.probabilities))
    if missing:
        raise PolicyReadError(f"{answer.question}: the answer has no options {missing}")
    total = math.fsum(answer.probabilities[o] for o in reading.options)
    return min(1.0, max(0.0, total))


def outcome_of(risk: float, thresholds: Thresholds) -> Outcome:
    if risk >= thresholds.upper:
        return Outcome.ADVERSE
    if risk < thresholds.lower:
        return Outcome.CLEAR
    return Outcome.UNCERTAIN


class Reading(FrozenModel):
    """What one answer says under a policy: its outcome and, if it had one, its risk."""

    outcome: Outcome
    risk: float | None = None


def read_answer(answer: Answer, reading: AdverseReading, thresholds: Thresholds | None) -> Reading:
    """The outcome of ``answer``. ``thresholds`` may be ``None`` only for a refusal.

    Raises :class:`PolicyReadError` when a probability arrives with no
    thresholds to read it against (a source bound without a record).
    """
    if isinstance(answer, Refused):
        return Reading(outcome=Outcome.UNAVAILABLE if is_fail_open(answer) else Outcome.REFUSED)
    risk = risk_of(answer, reading)
    if thresholds is None:
        raise PolicyReadError(f"{answer.question}: no thresholds for the source that answered")
    return Reading(outcome=outcome_of(risk, thresholds), risk=risk)


def apply_mode(action: Action, mode: DecisionMode) -> Action:
    """The action the use takes: ``action`` softened by ``mode``. Never ``escalate``."""
    if action is Action.ESCALATE:
        raise ValueError("an escalation must be settled before the mode applies")
    if mode is DecisionMode.SHADOW:
        return Action.PROCEED
    if mode is DecisionMode.ADVISORY and action is Action.DENY:
        return Action.FLAG
    return action
