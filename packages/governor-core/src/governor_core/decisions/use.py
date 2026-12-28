"""``DecisionUse``: one use's question, asked and turned into an action (architecture 7.3, plan 5.4).

A composition root builds one per use (the transition check, memory triage,
a guard) with its policy, its sources and its fail mode. Building it runs
the calibration gate (:func:`~governor_core.decisions.binding.bind_policy`),
so a use with a missing or unfitting record stops the service at startup.

:meth:`DecisionUse.decide` then:

1. asks the use's sources in order, through 5.2's
   :class:`~governor_core.decorators.DecisionFallback` (the decision model,
   then the LLM judge, then the fail mode);
2. reads the answer against the calibration record of the source that
   answered, never another model's;
3. if the policy says ``escalate``, asks the escalation source (the judge),
   and reads its answer against the judge's own record;
4. applies the mode, and returns a :class:`DecisionResult`.

A fail-closed use raises ``DecisionFallbackExhaustedError`` when no source
could answer, as in 5.2, but only if it can block (``can_block``); any other
use takes ``on_unavailable``, so advisory and shadow uses never block. Likewise
a fail-closed use whose escalation source is down raises only if the
escalation could have denied (``escalation_can_deny``), and otherwise takes
``escalation.unresolved``. A ``DecisionRequestError`` propagates. All are the
caller's to handle, and a guard blocks on either. When the chain fell back to
the escalation source itself, its answer counts as the escalation's: it is
not asked twice.

Each call opens a ``decision.<use>`` span of kind ``DECISION`` around the
sources' own spans, with the input text as its input and the
``governor.decision.*`` facts in
:class:`~governor_core.telemetry.DecisionAttr`: the use, its mode, question
and reading, the risk, the thresholds, the record applied and the action.
``mrg decisions calibrate`` fits new records from these spans and the
labels people annotate on them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from governor_core.decisions.binding import BoundPolicy, SourceBinding, bind_policy
from governor_core.decisions.calibration import CalibrationCatalog, CalibrationRecord
from governor_core.decisions.policy import (
    Action,
    DecisionPolicy,
    Outcome,
    Reading,
    apply_mode,
    read_answer,
)
from governor_core.decorators.fallback import (
    FAIL_MODE_SOURCE,
    DecisionFallback,
    DecisionFallbackExhaustedError,
    FallbackLink,
    falls_back,
)
from governor_core.fail_mode import FailMode
from governor_core.ports.decisions import Answer, DecisionClient, DecisionInput
from governor_core.ports.monitor import Monitor, NoopMonitor, Span, SpanKind
from governor_core.questions import QuestionCatalog
from governor_core.telemetry import DecisionAttr
from governor_core.types.base import FrozenModel
from governor_core.types.json import JsonValue

__all__ = ["DecisionResult", "DecisionSource", "DecisionUse", "decision_span_name"]


def decision_span_name(use: str) -> str:
    """``decision.<use>``: the policy span's name."""
    return f"decision.{use}"


@dataclass(frozen=True, slots=True)
class DecisionSource:
    """A client that may answer a use, the name it has in the wiring and the exact model it asks.

    Wrap ``client`` in its own ``Monitoring`` decorator (and its breaker),
    as 5.2's chain expects.
    """

    name: str
    model: str
    client: DecisionClient

    @property
    def binding(self) -> SourceBinding:
        return SourceBinding(name=self.name, model=self.model)


class DecisionResult(FrozenModel):
    """What a use decided, and from what."""

    use: str
    action: Action
    """``proceed``, ``flag`` or ``deny``: what the caller does."""
    would_act: Action
    """The action before the mode (a shadow use that would have denied says ``deny`` here)."""
    outcome: Outcome
    """The outcome the action came from (the escalation's, if it escalated)."""
    risk: float | None = None
    source: str
    """The source whose answer decided (``fail_mode`` if none answered)."""
    calibration: str | None = None
    """The record applied, ``<question ref>:<model>``, if an answer was read."""
    escalated: bool = False

    @property
    def denied(self) -> bool:
        return self.action is Action.DENY

    @property
    def flagged(self) -> bool:
        return self.action is Action.FLAG


class DecisionUse:
    """One use's decision: ask, read against the answering model's record, escalate, act."""

    def __init__(
        self,
        policy: DecisionPolicy,
        *,
        sources: Sequence[DecisionSource],
        fail_mode: FailMode,
        questions: QuestionCatalog,
        calibration: CalibrationCatalog,
        escalation: DecisionSource | None = None,
        monitor: Monitor | None = None,
    ) -> None:
        self._bound: BoundPolicy = bind_policy(
            policy,
            questions=questions,
            calibration=calibration,
            sources=[s.binding for s in sources],
            escalation=escalation.binding if escalation is not None else None,
        )
        # Fail closed only where the use can block: a use that cannot (advisory,
        # shadow, flag-only) keeps its mode's promise when nothing answers and
        # takes ``on_unavailable`` instead of raising.
        blocks = fail_mode is FailMode.CLOSED and self._bound.policy.can_block
        self._chain = DecisionFallback(
            [FallbackLink(s.name, s.client) for s in sources],
            fail_mode=FailMode.CLOSED if blocks else FailMode.OPEN,
        )
        self._models = {s.name: s.model for s in sources}
        self._escalation = escalation
        self._fail_mode = fail_mode
        self._monitor = monitor or NoopMonitor()

    @property
    def policy(self) -> DecisionPolicy:
        return self._bound.policy

    @property
    def bound(self) -> BoundPolicy:
        return self._bound

    async def decide(self, input: DecisionInput) -> DecisionResult:
        policy = self._bound.policy
        attributes: dict[str, JsonValue] = {
            DecisionAttr.USE: policy.use,
            DecisionAttr.QUESTION: policy.question,
            DecisionAttr.MODE: policy.mode.value,
            DecisionAttr.ADVERSE: policy.adverse.label,
        }
        with self._monitor.span(
            decision_span_name(policy.use), SpanKind.DECISION, attributes=attributes
        ) as span:
            span.set_input({"text": input.text})
            try:
                result = await self._decide(input, span)
            except BaseException as exc:
                span.record_error(exc)
                raise
            span.set_attributes(
                {
                    DecisionAttr.ACTION: result.action.value,
                    DecisionAttr.WOULD_ACT: result.would_act.value,
                    DecisionAttr.ESCALATED: result.escalated,
                }
            )
            span.set_output(result.model_dump(mode="json"))
            return result

    async def _decide(self, input: DecisionInput, span: Span) -> DecisionResult:
        policy = self._bound.policy
        questions = (self._bound.question,)
        sourced = await self._chain.decide_sourced(input, questions)
        record = self._bound.records.get(sourced.source)
        first = self._read(sourced.answers[0], record)
        span.set_attributes(
            {
                DecisionAttr.SOURCE: sourced.source,
                DecisionAttr.FALLBACK_FROM: list(sourced.fallback_from),
                DecisionAttr.OUTCOME: first.outcome.value,
                **self._record_attributes(sourced.source, record, first),
            }
        )
        action = policy.action_for(first.outcome)
        if action is not Action.ESCALATE:
            return self._result(action, first, sourced.source, record, escalated=False)

        escalation = self._escalation
        if escalation is None:  # bind_policy refuses this wiring; never reached
            raise RuntimeError(f"{policy.use} escalates with no escalation source")
        if sourced.source == escalation.name:
            # The chain fell back to the escalation source itself (same name,
            # same model, checked by bind_policy): its answer is already the
            # escalation's, and asking again would only repeat it.
            span.set_attributes(self._escalation_attributes(escalation, first, record))
            action = policy.action_for(first.outcome, escalated=True)
            return self._result(action, first, sourced.source, record, escalated=True)
        reading, escalation_record = await self._escalate(input, escalation)
        span.set_attributes(self._escalation_attributes(escalation, reading, escalation_record))
        action = policy.action_for(reading.outcome, escalated=True)
        return self._result(action, reading, escalation.name, escalation_record, escalated=True)

    async def _escalate(
        self, input: DecisionInput, escalation: DecisionSource
    ) -> tuple[Reading, CalibrationRecord | None]:
        record = self._bound.records.get(escalation.name)
        try:
            [answer] = await escalation.client.decide(input, (self._bound.question,))
        except Exception as exc:
            if not falls_back(exc):
                raise  # a request error, or a bug: not the escalation being down
            if self._fail_mode is FailMode.CLOSED and self._bound.policy.escalation_can_deny:
                # A fail-closed use blocks when nothing can settle it, as the
                # chain does when nothing answers, but only if the escalation
                # itself could have denied; otherwise it takes
                # ``escalation.unresolved``, which cannot be worse than a flag.
                raise DecisionFallbackExhaustedError([(escalation.name, exc)]) from exc
            return Reading(outcome=Outcome.UNAVAILABLE), record
        return self._read(answer, record), record

    def _read(self, answer: Answer, record: CalibrationRecord | None) -> Reading:
        thresholds = record.thresholds if record is not None else None
        return read_answer(answer, self._bound.policy.adverse, thresholds)

    @staticmethod
    def _escalation_attributes(
        escalation: DecisionSource, reading: Reading, record: CalibrationRecord | None
    ) -> dict[str, JsonValue]:
        attributes: dict[str, JsonValue] = {
            DecisionAttr.ESCALATION_MODEL: escalation.model,
            DecisionAttr.ESCALATION_OUTCOME: reading.outcome.value,
        }
        if reading.risk is not None:
            attributes[DecisionAttr.ESCALATION_RISK] = reading.risk
        if record is None:
            return attributes
        return attributes | {
            DecisionAttr.ESCALATION_CALIBRATION: record.id,
            DecisionAttr.ESCALATION_CALIBRATION_STATUS: record.status.value,
            DecisionAttr.ESCALATION_THRESHOLD_LOWER: record.thresholds.lower,
            DecisionAttr.ESCALATION_THRESHOLD_UPPER: record.thresholds.upper,
        }

    def _record_attributes(
        self, source: str, record: CalibrationRecord | None, reading: Reading
    ) -> dict[str, JsonValue]:
        if record is None or source == FAIL_MODE_SOURCE:
            return {}
        attributes: dict[str, JsonValue] = {
            DecisionAttr.MODEL: self._models.get(source, record.model),
            DecisionAttr.CALIBRATION: record.id,
            DecisionAttr.CALIBRATION_STATUS: record.status.value,
            DecisionAttr.THRESHOLD_LOWER: record.thresholds.lower,
            DecisionAttr.THRESHOLD_UPPER: record.thresholds.upper,
        }
        if reading.risk is not None:
            attributes[DecisionAttr.RISK] = reading.risk
        return attributes

    def _result(
        self,
        action: Action,
        reading: Reading,
        source: str,
        record: CalibrationRecord | None,
        *,
        escalated: bool,
    ) -> DecisionResult:
        policy = self._bound.policy
        return DecisionResult(
            use=policy.use,
            action=apply_mode(action, policy.mode),
            would_act=action,
            outcome=reading.outcome,
            risk=reading.risk,
            source=source,
            calibration=record.id if record is not None and reading.risk is not None else None,
            escalated=escalated,
        )
