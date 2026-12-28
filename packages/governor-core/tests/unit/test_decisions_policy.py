"""``DecisionPolicy`` (plan 5.4): reading answers as a risk, outcomes, actions and modes."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from governor_core.decisions import (
    Action,
    AdverseReading,
    DecisionMode,
    DecisionPolicy,
    Escalation,
    Outcome,
    PolicyReadError,
    Thresholds,
    apply_mode,
    outcome_of,
    read_answer,
    risk_of,
)
from governor_core.ports.decisions import (
    Distribution,
    Probability,
    Question,
    QuestionKind,
    Refused,
)

PRED = Question(name="t.ok", version=1, kind=QuestionKind.PREDICATE, instructions="Ok?")
SCORE = Question(
    name="t.score",
    version=1,
    kind=QuestionKind.SCORE,
    instructions="Rate it.",
    options=("bad", "weak", "good"),
)
BAND = Thresholds(lower=0.3, upper=0.7)


def _policy(**changes: object) -> DecisionPolicy:
    fields: dict[str, object] = {
        "use": "check",
        "question": "t.ok@v1",
        "mode": DecisionMode.ENFORCE,
        "adverse": {"when": False},
        "on_adverse": Action.DENY,
        "on_uncertain": Action.ESCALATE,
        "on_refusal": Action.ESCALATE,
        "on_unavailable": Action.DENY,
        "escalation": {"to": "llm-judge", "unresolved": Action.DENY},
    }
    fields.update(changes)
    return DecisionPolicy.model_validate(fields)


def test_a_predicate_reads_as_the_probability_of_the_adverse_value() -> None:
    answer = Probability(question="t.ok", p=0.8)
    assert risk_of(answer, AdverseReading(when=True)) == 0.8
    assert risk_of(answer, AdverseReading(when=False)) == pytest.approx(0.2)


def test_a_distribution_reads_as_the_sum_over_the_adverse_options() -> None:
    answer = Distribution(question="t.score", probabilities={"bad": 0.1, "weak": 0.3, "good": 0.6})
    assert risk_of(answer, AdverseReading(options=("bad", "weak"))) == pytest.approx(0.4)


def test_a_reading_that_does_not_fit_the_answer_is_an_error() -> None:
    with pytest.raises(PolicyReadError):
        risk_of(Probability(question="t.ok", p=0.5), AdverseReading(options=("bad",)))
    with pytest.raises(PolicyReadError):
        risk_of(
            Distribution(question="t.score", probabilities={"bad": 0.5, "good": 0.5}),
            AdverseReading(when=True),
        )


@pytest.mark.parametrize(
    ("reading", "question", "fits"),
    [
        (AdverseReading(when=False), PRED, True),
        (AdverseReading(options=("bad",)), PRED, False),
        (AdverseReading(options=("bad", "weak")), SCORE, True),
        (AdverseReading(when=True), SCORE, False),
        (AdverseReading(options=("awful",)), SCORE, False),
        (AdverseReading(options=("bad", "weak", "good")), SCORE, False),
    ],
)
def test_a_reading_is_checked_against_its_question(
    reading: AdverseReading, question: Question, fits: bool
) -> None:
    if fits:
        reading.check(question)
    else:
        with pytest.raises(PolicyReadError):
            reading.check(question)


def test_a_reading_names_one_form_and_round_trips_through_its_label() -> None:
    with pytest.raises(ValidationError):
        AdverseReading()
    with pytest.raises(ValidationError):
        AdverseReading(when=True, options=("a",))
    for reading in (AdverseReading(when=False), AdverseReading(options=("bad", "weak"))):
        assert AdverseReading.from_label(reading.label) == reading
    with pytest.raises(ValueError):
        AdverseReading.from_label("sometimes")


@pytest.mark.parametrize(
    ("risk", "outcome"),
    [
        (0.0, Outcome.CLEAR),
        (0.29, Outcome.CLEAR),
        (0.3, Outcome.UNCERTAIN),
        (0.69, Outcome.UNCERTAIN),
        (0.7, Outcome.ADVERSE),
        (1.0, Outcome.ADVERSE),
    ],
)
def test_the_band_splits_risk_into_three_outcomes(risk: float, outcome: Outcome) -> None:
    assert outcome_of(risk, BAND) is outcome


def test_thresholds_are_ordered() -> None:
    with pytest.raises(ValidationError):
        Thresholds(lower=0.8, upper=0.2)


def test_a_refusal_and_a_fail_open_stand_in_are_different_outcomes() -> None:
    reading = AdverseReading(when=False)
    refused = read_answer(Refused(question="t.ok", reason="policy"), reading, None)
    stand_in = read_answer(Refused(question="t.ok", fail_open=True), reading, None)
    assert refused.outcome is Outcome.REFUSED
    assert stand_in.outcome is Outcome.UNAVAILABLE
    assert refused.risk is None


def test_a_probability_with_no_thresholds_is_a_wiring_error() -> None:
    with pytest.raises(PolicyReadError):
        read_answer(Probability(question="t.ok", p=0.5), AdverseReading(when=False), None)


def test_read_answer_gives_the_outcome_and_the_risk() -> None:
    reading = read_answer(Probability(question="t.ok", p=0.1), AdverseReading(when=False), BAND)
    assert reading.outcome is Outcome.ADVERSE
    assert reading.risk == pytest.approx(0.9)


def test_actions_by_outcome_and_after_an_escalation() -> None:
    policy = _policy()
    assert policy.action_for(Outcome.CLEAR) is Action.PROCEED
    assert policy.action_for(Outcome.ADVERSE) is Action.DENY
    assert policy.action_for(Outcome.UNCERTAIN) is Action.ESCALATE
    assert policy.action_for(Outcome.REFUSED) is Action.ESCALATE
    assert policy.action_for(Outcome.UNAVAILABLE) is Action.DENY
    # An escalation's answer never escalates again.
    assert policy.action_for(Outcome.CLEAR, escalated=True) is Action.PROCEED
    assert policy.action_for(Outcome.ADVERSE, escalated=True) is Action.DENY
    for outcome in (Outcome.UNCERTAIN, Outcome.REFUSED, Outcome.UNAVAILABLE):
        assert policy.action_for(outcome, escalated=True) is Action.DENY


def test_policy_validation() -> None:
    with pytest.raises(ValidationError, match="needs an `escalation`"):
        _policy(escalation=None)
    with pytest.raises(ValidationError, match="no action escalates"):
        _policy(on_uncertain=Action.FLAG, on_refusal=Action.FLAG)
    with pytest.raises(ValidationError, match="on_adverse"):
        _policy(on_adverse=Action.PROCEED)
    with pytest.raises(ValidationError, match="on_unavailable"):
        _policy(on_unavailable=Action.ESCALATE)
    with pytest.raises(ValidationError):
        Escalation(to="judge", unresolved=Action.ESCALATE)
    with pytest.raises(ValidationError):
        _policy(question="t.ok")  # a version is required
    with pytest.raises(ValidationError):
        _policy(extra_field=1)


def test_only_an_enforcing_use_with_a_deny_can_block() -> None:
    assert _policy().can_block
    assert not _policy(mode=DecisionMode.ADVISORY).can_block
    assert not _policy(mode=DecisionMode.SHADOW).can_block
    flags_only = _policy(
        on_adverse=Action.FLAG,
        on_unavailable=Action.PROCEED,
        escalation={"to": "llm-judge", "unresolved": Action.FLAG},
    )
    assert not flags_only.can_block
    # A deny only after escalating still blocks.
    assert _policy(
        on_adverse=Action.FLAG,
        on_unavailable=Action.PROCEED,
        escalation={"to": "llm-judge", "unresolved": Action.DENY},
    ).can_block


@pytest.mark.parametrize(
    ("mode", "deny", "flag"),
    [
        (DecisionMode.ENFORCE, Action.DENY, Action.FLAG),
        (DecisionMode.ADVISORY, Action.FLAG, Action.FLAG),
        (DecisionMode.SHADOW, Action.PROCEED, Action.PROCEED),
    ],
)
def test_the_mode_softens_the_action(mode: DecisionMode, deny: Action, flag: Action) -> None:
    assert apply_mode(Action.DENY, mode) is deny
    assert apply_mode(Action.FLAG, mode) is flag
    assert apply_mode(Action.PROCEED, mode) is Action.PROCEED
    with pytest.raises(ValueError):
        apply_mode(Action.ESCALATE, mode)
