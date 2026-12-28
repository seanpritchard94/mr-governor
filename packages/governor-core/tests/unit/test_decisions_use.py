"""The calibration gate and ``DecisionUse`` (plan 5.4): startup checks, per-model thresholds, escalation, spans."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field

import pytest

from governor_core.decisions import (
    Action,
    CalibrationCatalog,
    CalibrationGateError,
    CalibrationRecord,
    DecisionMode,
    DecisionPolicy,
    DecisionResult,
    DecisionSource,
    DecisionUse,
    Outcome,
    SourceBinding,
    bind_policy,
    core_calibration_records,
)
from governor_core.decorators import DecisionFallbackExhaustedError
from governor_core.errors import StartupError
from governor_core.fail_mode import FailMode
from governor_core.ports.decisions import (
    Answer,
    DecisionClient,
    DecisionInput,
    DecisionRequestError,
    DecisionUnavailableError,
    Probability,
    Question,
    Refused,
    StubDecisionClient,
)
from governor_core.ports.model import ModelRequest, ModelResponse
from governor_core.ports.monitor import Span, SpanKind
from governor_core.questions import core_question_catalog, question_digest
from governor_core.telemetry import DecisionAttr
from governor_core.types.json import JsonValue

QUESTIONS = core_question_catalog()
REF = "transition.justified@v1"
QUESTION = QUESTIONS.resolve(REF)
NAME = QUESTION.name
INPUT = DecisionInput(text="a phase visit")


def _record(model: str, lower: float, upper: float, **changes: object) -> CalibrationRecord:
    fields: dict[str, object] = {
        "question": REF,
        "question_digest": question_digest(QUESTION),
        "model": model,
        "status": "provisional",
        "adverse": {"when": False},
        "thresholds": {"lower": lower, "upper": upper},
        "basis": "a test",
        "fitted_on": "2026-12-28",
    }
    fields.update(changes)
    return CalibrationRecord.model_validate(fields)


CALIBRATED = {
    "status": "calibrated",
    "dataset": "phoenix:ds@v1",
    "targets": {},
    "metrics": {
        "examples": 40,
        "adverse": 20,
        "clear": 20,
        "false_positive_rate": 0,
        "miss_rate": 0,
        "uncertain_rate": 0,
        "adverse_recall": 1,
    },
}

# Jev and the judge read the same probability differently: thresholds per model.
RECORDS = CalibrationCatalog(
    records=(_record("jev-1.16.0", 0.3, 0.6), _record("claude-haiku-5-5", 0.4, 0.8))
)


def _policy(**changes: object) -> DecisionPolicy:
    fields: dict[str, object] = {
        "use": "transition-check",
        "question": REF,
        "mode": DecisionMode.ADVISORY,
        "adverse": {"when": False},
        "on_adverse": Action.DENY,
        "on_uncertain": Action.ESCALATE,
        "on_refusal": Action.FLAG,
        "on_unavailable": Action.PROCEED,
        "escalation": {"to": "llm-judge", "unresolved": Action.FLAG},
    }
    fields.update(changes)
    return DecisionPolicy.model_validate(fields)


JEV = SourceBinding("decisions-api", "jev-1.16.0")
JUDGE = SourceBinding("llm-judge", "claude-haiku-5-5")


def _p(p: float) -> StubDecisionClient:
    return StubDecisionClient({NAME: Probability(question=NAME, p=p)})


class _Failing:
    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls = 0

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        self.calls += 1
        raise self.error


@dataclass
class _Span:
    name: str
    attributes: dict[str, JsonValue] = field(default_factory=dict)
    input: JsonValue = None
    output: JsonValue = None
    error: BaseException | str | None = None

    def set_input(self, value: JsonValue) -> None:
        self.input = value

    def set_output(self, value: JsonValue) -> None:
        self.output = value

    def set_attributes(self, attributes: Mapping[str, JsonValue]) -> None:
        self.attributes.update(attributes)

    def record_model_call(self, request: ModelRequest, response: ModelResponse) -> None:
        pass

    def record_error(self, error: BaseException | str) -> None:
        self.error = error

    def add_event(self, name: str, attributes: Mapping[str, JsonValue]) -> None:
        pass


class _Monitor:
    def __init__(self) -> None:
        self.spans: list[_Span] = []

    def span(
        self, name: str, kind: SpanKind, *, attributes: Mapping[str, JsonValue] | None = None
    ) -> AbstractContextManager[Span]:
        assert kind is SpanKind.DECISION
        return self._span(name, attributes)

    @contextmanager
    def _span(self, name: str, attributes: Mapping[str, JsonValue] | None) -> Iterator[Span]:
        span = _Span(name, dict(attributes or {}))
        self.spans.append(span)
        yield span

    def inject(self, carrier: MutableMapping[str, str]) -> None:
        pass

    def attach(self, carrier: Mapping[str, str]) -> AbstractContextManager[None]:
        return nullcontext()

    def shutdown(self) -> None:
        pass


def _use(
    first: DecisionClient,
    *,
    judge: DecisionClient | None = None,
    policy: DecisionPolicy | None = None,
    fallback_judge: DecisionClient | None = None,
    fail_mode: FailMode = FailMode.OPEN,
    monitor: _Monitor | None = None,
) -> DecisionUse:
    sources = [DecisionSource(JEV.name, JEV.model, first)]
    if fallback_judge is not None:
        sources.append(DecisionSource(JUDGE.name, JUDGE.model, fallback_judge))
    escalation = DecisionSource(JUDGE.name, JUDGE.model, judge) if judge is not None else None
    return DecisionUse(
        policy or _policy(),
        sources=sources,
        fail_mode=fail_mode,
        questions=QUESTIONS,
        calibration=RECORDS,
        escalation=escalation,
        monitor=monitor,
    )


def _decide(use: DecisionUse) -> DecisionResult:
    return asyncio.run(use.decide(INPUT))


# ----- The gate ---------------------------------------------------------------


def test_the_gate_binds_every_source_to_its_own_record() -> None:
    bound = bind_policy(
        _policy(), questions=QUESTIONS, calibration=RECORDS, sources=[JEV], escalation=JUDGE
    )
    assert bound.question == QUESTION
    assert bound.records["decisions-api"].model == "jev-1.16.0"
    assert bound.records["llm-judge"].model == "claude-haiku-5-5"


def test_a_source_with_no_record_stops_startup() -> None:
    with pytest.raises(CalibrationGateError, match="no calibration record") as caught:
        bind_policy(
            _policy(),
            questions=QUESTIONS,
            calibration=CalibrationCatalog(records=(RECORDS.records[0],)),
            sources=[JEV],
            escalation=JUDGE,
        )
    assert isinstance(caught.value, StartupError)
    assert caught.value.use == "transition-check"


def test_a_use_that_can_block_needs_calibrated_records() -> None:
    blocking = _policy(mode=DecisionMode.ENFORCE)
    with pytest.raises(CalibrationGateError, match="must be calibrated") as caught:
        bind_policy(
            blocking, questions=QUESTIONS, calibration=RECORDS, sources=[JEV], escalation=JUDGE
        )
    assert len(caught.value.problems) == 2  # both sources named at once
    calibrated = CalibrationCatalog(
        records=(
            _record("jev-1.16.0", 0.3, 0.6, **CALIBRATED),
            _record("claude-haiku-5-5", 0.4, 0.8, **CALIBRATED),
        )
    )
    bind_policy(
        blocking, questions=QUESTIONS, calibration=calibrated, sources=[JEV], escalation=JUDGE
    )


def test_an_enforcing_use_that_only_flags_may_run_on_provisional_records() -> None:
    flags = _policy(
        mode=DecisionMode.ENFORCE,
        on_adverse=Action.FLAG,
        escalation={"to": "llm-judge", "unresolved": Action.FLAG},
    )
    bind_policy(flags, questions=QUESTIONS, calibration=RECORDS, sources=[JEV], escalation=JUDGE)


def test_a_record_fitted_on_other_content_or_another_reading_is_refused() -> None:
    stale = _record("jev-1.16.0", 0.3, 0.6, question_digest="sha256:" + "0" * 64)
    with pytest.raises(CalibrationGateError, match="different content"):
        bind_policy(
            _policy(escalation=None, on_uncertain=Action.FLAG),
            questions=QUESTIONS,
            calibration=CalibrationCatalog(records=(stale,)),
            sources=[JEV],
        )
    other = _record("jev-1.16.0", 0.3, 0.6, adverse={"when": True})
    with pytest.raises(CalibrationGateError, match="reads answers as when:true"):
        bind_policy(
            _policy(escalation=None, on_uncertain=Action.FLAG),
            questions=QUESTIONS,
            calibration=CalibrationCatalog(records=(other,)),
            sources=[JEV],
        )


def test_gate_wiring_errors() -> None:
    with pytest.raises(CalibrationGateError, match="no escalation source"):
        bind_policy(_policy(), questions=QUESTIONS, calibration=RECORDS, sources=[JEV])
    with pytest.raises(CalibrationGateError, match="no decision source"):
        bind_policy(
            _policy(), questions=QUESTIONS, calibration=RECORDS, sources=[], escalation=JUDGE
        )
    with pytest.raises(CalibrationGateError, match="unknown question"):
        bind_policy(
            _policy(question="transition.justified@v9"),
            questions=QUESTIONS,
            calibration=RECORDS,
            sources=[JEV],
            escalation=JUDGE,
        )
    with pytest.raises(CalibrationGateError, match="options"):
        bind_policy(
            _policy(adverse={"options": ["a"]}),
            questions=QUESTIONS,
            calibration=RECORDS,
            sources=[JEV],
            escalation=JUDGE,
        )
    with pytest.raises(CalibrationGateError, match="two models"):
        bind_policy(
            _policy(),
            questions=QUESTIONS,
            calibration=RECORDS,
            sources=[JEV, SourceBinding("llm-judge", "jev-1.16.0")],
            escalation=JUDGE,
        )


def test_the_shipped_records_let_an_advisory_transition_check_start() -> None:
    bind_policy(
        _policy(),
        questions=QUESTIONS,
        calibration=core_calibration_records(),
        sources=[JEV],
        escalation=JUDGE,
    )
    with pytest.raises(CalibrationGateError, match="must be calibrated"):
        bind_policy(
            _policy(mode=DecisionMode.ENFORCE),
            questions=QUESTIONS,
            calibration=core_calibration_records(),
            sources=[JEV],
            escalation=JUDGE,
        )


def test_building_a_use_runs_the_gate() -> None:
    with pytest.raises(CalibrationGateError):
        _use(_p(0.9))  # escalates, but no judge is wired


# ----- Deciding ---------------------------------------------------------------


def test_a_clear_answer_proceeds_and_an_adverse_one_is_softened_by_the_mode() -> None:
    clear = _decide(_use(_p(0.9), judge=_p(0.9)))  # risk 0.1 < 0.3
    assert clear.action is Action.PROCEED
    adverse = _use(_p(0.2), judge=_p(0.9))  # risk 0.8 >= 0.6
    result = _decide(adverse)
    assert result.outcome is Outcome.ADVERSE
    assert result.would_act is Action.DENY
    assert result.action is Action.FLAG  # advisory
    assert result.calibration == "transition.justified@v1:jev-1.16.0"


def test_enforce_denies_and_shadow_proceeds() -> None:
    calibrated = CalibrationCatalog(
        records=(
            _record("jev-1.16.0", 0.3, 0.6, **CALIBRATED),
            _record("claude-haiku-5-5", 0.4, 0.8, **CALIBRATED),
        )
    )
    for mode, action in (
        (DecisionMode.ENFORCE, Action.DENY),
        (DecisionMode.SHADOW, Action.PROCEED),
    ):
        use = DecisionUse(
            _policy(mode=mode),
            sources=[DecisionSource(JEV.name, JEV.model, _p(0.2))],
            fail_mode=FailMode.CLOSED,
            questions=QUESTIONS,
            calibration=calibrated,
            escalation=DecisionSource(JUDGE.name, JUDGE.model, _p(0.9)),
        )
        result = asyncio.run(use.decide(INPUT))
        assert result.action is action
        assert result.would_act is Action.DENY


def test_the_uncertain_band_escalates_to_the_judge_read_against_its_own_record() -> None:
    # Jev's risk 0.5 is uncertain under Jev's band (0.3, 0.6). The judge's risk
    # 0.7 would be adverse under Jev's band but is uncertain under its own
    # (0.4, 0.8), so the escalation is unresolved: flag.
    judge = _p(0.3)
    result = _decide(_use(_p(0.5), judge=judge))
    assert result.escalated
    assert result.source == "llm-judge"
    assert result.outcome is Outcome.UNCERTAIN
    assert result.action is Action.FLAG
    assert result.calibration == "transition.justified@v1:claude-haiku-5-5"
    cleared = _decide(_use(_p(0.5), judge=_p(0.95)))
    assert cleared.action is Action.PROCEED


def test_a_down_judge_is_unresolved_and_a_request_error_propagates() -> None:
    down = _Failing(DecisionUnavailableError("down"))
    result = _decide(_use(_p(0.5), judge=down))
    assert result.outcome is Outcome.UNAVAILABLE
    assert result.action is Action.FLAG
    with pytest.raises(DecisionRequestError):
        _decide(_use(_p(0.5), judge=_Failing(DecisionRequestError("bad"))))


def test_the_answering_link_picks_the_record() -> None:
    # Jev is down; the chain's judge answers p 0.2 (risk 0.8): adverse under the
    # judge's band (0.4, 0.8), though Jev's band would say the same for less.
    result = _decide(
        _use(_Failing(DecisionUnavailableError("down")), judge=_p(0.9), fallback_judge=_p(0.2))
    )
    assert result.source == "llm-judge"
    assert result.outcome is Outcome.ADVERSE
    assert result.calibration == "transition.justified@v1:claude-haiku-5-5"


def test_a_judge_that_answered_by_fallback_is_not_asked_again() -> None:
    # The judge answers p 0.3 (risk 0.7), uncertain under its own band: that
    # answer is already the escalation's, so it settles as unresolved.
    escalation = _Failing(AssertionError("asked twice"))
    monitor = _Monitor()
    result = _decide(
        _use(
            _Failing(DecisionUnavailableError("down")),
            judge=escalation,
            fallback_judge=_p(0.3),
            monitor=monitor,
        )
    )
    assert escalation.calls == 0
    assert result.escalated
    [span] = monitor.spans
    assert span.attributes[DecisionAttr.ESCALATION_MODEL] == "claude-haiku-5-5"
    assert span.attributes[DecisionAttr.ESCALATION_OUTCOME] == "uncertain"
    assert span.attributes[DecisionAttr.ESCALATION_RISK] == pytest.approx(0.7)
    assert result.outcome is Outcome.UNCERTAIN
    assert result.action is Action.FLAG


def test_a_fail_closed_use_that_can_block_raises_when_its_escalation_is_down() -> None:
    calibrated = CalibrationCatalog(
        records=(
            _record("jev-1.16.0", 0.3, 0.6, **CALIBRATED),
            _record("claude-haiku-5-5", 0.4, 0.8, **CALIBRATED),
        )
    )
    use = DecisionUse(
        _policy(mode=DecisionMode.ENFORCE),
        sources=[DecisionSource(JEV.name, JEV.model, _p(0.5))],
        fail_mode=FailMode.CLOSED,
        questions=QUESTIONS,
        calibration=calibrated,
        escalation=DecisionSource(
            JUDGE.name, JUDGE.model, _Failing(DecisionUnavailableError("down"))
        ),
    )
    with pytest.raises(DecisionFallbackExhaustedError):
        asyncio.run(use.decide(INPUT))


def test_a_fail_closed_use_that_cannot_block_keeps_its_mode_when_escalation_is_down() -> None:
    down = _Failing(DecisionUnavailableError("down"))
    for mode, action in (
        (DecisionMode.ADVISORY, Action.FLAG),
        (DecisionMode.SHADOW, Action.PROCEED),
    ):
        result = _decide(
            _use(_p(0.5), judge=down, fail_mode=FailMode.CLOSED, policy=_policy(mode=mode))
        )
        assert result.outcome is Outcome.UNAVAILABLE
        assert result.action is action


def test_refusal_and_fail_open_take_their_own_actions() -> None:
    refusing = StubDecisionClient({NAME: Refused(question=NAME, reason="no")})
    refused = _decide(_use(refusing, judge=_p(0.9)))
    assert refused.outcome is Outcome.REFUSED
    assert refused.action is Action.FLAG
    down = _use(_Failing(DecisionUnavailableError("down")), judge=_p(0.9))
    stand_in = _decide(down)
    assert stand_in.outcome is Outcome.UNAVAILABLE
    assert stand_in.action is Action.PROCEED  # on_unavailable
    assert stand_in.source == "fail_mode"
    assert stand_in.calibration is None


def test_a_fail_closed_use_that_can_block_raises_when_nothing_answers() -> None:
    monitor = _Monitor()
    calibrated = CalibrationCatalog(
        records=(
            _record("jev-1.16.0", 0.3, 0.6, **CALIBRATED),
            _record("claude-haiku-5-5", 0.4, 0.8, **CALIBRATED),
        )
    )
    use = DecisionUse(
        _policy(mode=DecisionMode.ENFORCE),
        sources=[DecisionSource(JEV.name, JEV.model, _Failing(DecisionUnavailableError("down")))],
        fail_mode=FailMode.CLOSED,
        questions=QUESTIONS,
        calibration=calibrated,
        escalation=DecisionSource(JUDGE.name, JUDGE.model, _p(0.9)),
        monitor=monitor,
    )
    with pytest.raises(DecisionFallbackExhaustedError):
        _decide(use)
    assert isinstance(monitor.spans[0].error, DecisionFallbackExhaustedError)


def test_the_policy_span_records_what_calibration_reads_back() -> None:
    monitor = _Monitor()
    _decide(_use(_p(0.5), judge=_p(0.3), monitor=monitor))
    [span] = monitor.spans
    assert span.name == "decision.transition-check"
    assert span.input == {"text": "a phase visit"}
    a = span.attributes
    assert a[DecisionAttr.USE] == "transition-check"
    assert a[DecisionAttr.QUESTION] == REF
    assert a[DecisionAttr.MODE] == "advisory"
    assert a[DecisionAttr.ADVERSE] == "when:false"
    assert a[DecisionAttr.SOURCE] == "decisions-api"
    assert a[DecisionAttr.MODEL] == "jev-1.16.0"
    assert a[DecisionAttr.RISK] == pytest.approx(0.5)
    assert a[DecisionAttr.THRESHOLD_LOWER] == 0.3
    assert a[DecisionAttr.THRESHOLD_UPPER] == 0.6
    assert a[DecisionAttr.CALIBRATION] == "transition.justified@v1:jev-1.16.0"
    assert a[DecisionAttr.CALIBRATION_STATUS] == "provisional"
    assert a[DecisionAttr.OUTCOME] == "uncertain"
    assert a[DecisionAttr.ESCALATED] is True
    assert a[DecisionAttr.ESCALATION_MODEL] == "claude-haiku-5-5"
    assert a[DecisionAttr.ESCALATION_RISK] == pytest.approx(0.7)
    assert a[DecisionAttr.ESCALATION_OUTCOME] == "uncertain"
    assert a[DecisionAttr.ESCALATION_CALIBRATION] == "transition.justified@v1:claude-haiku-5-5"
    assert a[DecisionAttr.ESCALATION_CALIBRATION_STATUS] == "provisional"
    assert a[DecisionAttr.ESCALATION_THRESHOLD_LOWER] == 0.4
    assert a[DecisionAttr.ESCALATION_THRESHOLD_UPPER] == 0.8
    assert a[DecisionAttr.ACTION] == "flag"
    assert a[DecisionAttr.WOULD_ACT] == "flag"
    assert isinstance(span.output, dict) and span.output["action"] == "flag"


def test_a_fail_closed_use_that_cannot_block_does_not_raise_when_nothing_answers() -> None:
    result = _decide(
        _use(
            _Failing(DecisionUnavailableError("down")),
            judge=_p(0.9),
            fail_mode=FailMode.CLOSED,
            policy=_policy(mode=DecisionMode.SHADOW),
        )
    )
    assert result.outcome is Outcome.UNAVAILABLE
    assert result.action is Action.PROCEED


def test_a_down_escalation_raises_only_if_the_escalation_could_deny() -> None:
    calibrated = CalibrationCatalog(
        records=(
            _record("jev-1.16.0", 0.3, 0.6, **CALIBRATED),
            _record("claude-haiku-5-5", 0.4, 0.8, **CALIBRATED),
        )
    )
    policy = _policy(
        mode=DecisionMode.ENFORCE,
        on_adverse=Action.FLAG,
        on_refusal=Action.DENY,
        escalation={"to": "llm-judge", "unresolved": Action.FLAG},
    )
    assert policy.can_block and not policy.escalation_can_deny
    use = DecisionUse(
        policy,
        sources=[DecisionSource(JEV.name, JEV.model, _p(0.5))],
        fail_mode=FailMode.CLOSED,
        questions=QUESTIONS,
        calibration=calibrated,
        escalation=DecisionSource(
            JUDGE.name, JUDGE.model, _Failing(DecisionUnavailableError("down"))
        ),
    )
    result = asyncio.run(use.decide(INPUT))
    assert result.action is Action.FLAG
