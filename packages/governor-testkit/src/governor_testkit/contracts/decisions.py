"""The ``DecisionClient`` contract: one answer per question, in order, each fitting its question.

The ``decision_client`` fixture should answer :data:`CONTRACT_QUESTIONS`
(it may refuse any of them: a refusal is a valid answer).
"""

from __future__ import annotations

import pytest

from governor_core.ports.decisions import DecisionClient, DecisionInput, Question, QuestionKind
from governor_testkit.contracts._support import run
from governor_testkit.decisions import answer_fits

__all__ = ["CONTRACT_INPUT", "CONTRACT_QUESTIONS", "DecisionClientContract"]

CONTRACT_INPUT = DecisionInput(text="The model scored 0.91 on the holdout set.")

CONTRACT_QUESTIONS = (
    Question(
        name="contract.passes",
        version=1,
        kind=QuestionKind.PREDICATE,
        instructions="Does the text report a score above 0.9?",
    ),
    Question(
        name="contract.next",
        version=1,
        kind=QuestionKind.CHOICE,
        instructions="Which phase should run next?",
        options=("tuning", "evaluation"),
    ),
    Question(
        name="contract.quality",
        version=1,
        kind=QuestionKind.SCORE,
        instructions="How good is the result?",
        options=("poor", "fair", "good"),
    ),
)


class DecisionClientContract:
    @pytest.fixture
    def decision_client(self) -> DecisionClient:
        raise NotImplementedError("override decision_client")

    def test_satisfies_the_protocol(self, decision_client: DecisionClient) -> None:
        assert isinstance(decision_client, DecisionClient)

    def test_one_fitting_answer_per_question_in_order(
        self, decision_client: DecisionClient
    ) -> None:
        answers = run(decision_client.decide(CONTRACT_INPUT, CONTRACT_QUESTIONS))
        assert len(answers) == len(CONTRACT_QUESTIONS)
        for answer, question in zip(answers, CONTRACT_QUESTIONS, strict=True):
            assert answer_fits(answer, question), (answer, question.name)

    def test_order_follows_the_questions(self, decision_client: DecisionClient) -> None:
        reversed_questions = tuple(reversed(CONTRACT_QUESTIONS))
        answers = run(decision_client.decide(CONTRACT_INPUT, reversed_questions))
        assert [a.question for a in answers] == [q.name for q in reversed_questions]

    def test_no_questions_no_answers(self, decision_client: DecisionClient) -> None:
        assert run(decision_client.decide(CONTRACT_INPUT, ())) == ()
