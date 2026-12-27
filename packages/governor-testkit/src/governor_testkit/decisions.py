"""A stub decision client: scripted answers by question name, checked against each question."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from governor_core.ports.decisions import (
    Answer,
    DecisionInput,
    Distribution,
    Probability,
    Question,
    QuestionKind,
    Refused,
)
from governor_testkit.scripted_llm import ScriptError

__all__ = ["DecisionCall", "ScriptedAnswer", "ScriptedDecisionClient", "answer_fits"]

type ScriptedAnswer = (
    float | Mapping[str, float] | Answer | Callable[[DecisionInput, Question], Answer]
)
"""A probability (for a predicate), option probabilities (for a choice or a
score), a ready answer, or a function that computes one."""


@dataclass(frozen=True, slots=True)
class DecisionCall:
    input: DecisionInput
    questions: tuple[Question, ...]


def answer_fits(answer: Answer, question: Question) -> bool:
    """Whether ``answer`` is a valid answer to ``question`` (the port's contract)."""
    if answer.question != question.name:
        return False
    if isinstance(answer, Refused):
        return True
    if question.kind is QuestionKind.PREDICATE:
        return isinstance(answer, Probability)
    return isinstance(answer, Distribution) and set(answer.probabilities) == set(question.options)


class ScriptedDecisionClient:
    """Answers questions from a script keyed by question name.

    An unscripted question is :class:`Refused` (as a decision model may
    refuse), unless ``strict`` is set, when it is a :class:`ScriptError`.
    A scripted answer that does not fit its question (a probability for a
    choice, a distribution over other options) is a :class:`ScriptError`,
    so a test cannot pass on an answer the real port would never return.
    Every call is kept in :attr:`calls`.
    """

    def __init__(
        self, answers: Mapping[str, ScriptedAnswer] | None = None, *, strict: bool = False
    ) -> None:
        self._answers = dict(answers or {})
        self._strict = strict
        self.calls: list[DecisionCall] = []

    def script(self, name: str, answer: ScriptedAnswer) -> None:
        self._answers[name] = answer

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        self.calls.append(DecisionCall(input, questions))
        return tuple(self._answer(input, q) for q in questions)

    def _answer(self, input: DecisionInput, question: Question) -> Answer:
        scripted = self._answers.get(question.name)
        if scripted is None:
            if self._strict:
                raise ScriptError(f"question {question.name!r} is not scripted")
            return Refused(question=question.name, reason="unscripted")
        answer = _build(scripted, input, question)
        if not answer_fits(answer, question):
            raise ScriptError(
                f"the scripted answer {answer!r} does not fit question {question.name!r}"
            )
        return answer


def _build(scripted: ScriptedAnswer, input: DecisionInput, question: Question) -> Answer:
    if isinstance(scripted, Probability | Distribution | Refused):
        return scripted
    if callable(scripted):
        return scripted(input, question)
    if isinstance(scripted, bool):
        raise ScriptError(f"a scripted probability must be a number, not {scripted}")
    if isinstance(scripted, float | int):
        if not math.isfinite(scripted):
            raise ScriptError(f"a scripted probability must be finite, not {scripted}")
        return Probability(question=question.name, p=float(scripted))
    return Distribution(question=question.name, probabilities=dict(scripted))
