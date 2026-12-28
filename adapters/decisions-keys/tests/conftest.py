"""A decision client that answers like a vendor with narrow question keys.

:class:`NarrowKeys` refuses a request whose question names are not 1 to 64
characters of ``[A-Za-z0-9_-]`` (HTTP 400, as Google's Gemini Decision models
answer through OpenRouter, decision record 0032) and otherwise answers every
question with a fitting, even answer. Tests get one through the ``narrow``
fixture.
"""

from __future__ import annotations

import re

import pytest

from governor_core.ports.decisions import (
    Answer,
    DecisionInput,
    DecisionRequestError,
    Distribution,
    Probability,
    Question,
    QuestionKind,
)

__all__ = ["NarrowKeys", "narrow"]

_KEY = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class NarrowKeys:
    def __init__(self) -> None:
        self.asked: list[tuple[str, ...]] = []

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        self.asked.append(tuple(q.name for q in questions))
        bad = [q.name for q in questions if not _KEY.match(q.name)]
        if bad:
            raise DecisionRequestError(f"question keys {bad} are not [A-Za-z0-9_-]", status=400)
        return tuple(_even(q) for q in questions)


def _even(question: Question) -> Answer:
    if question.kind is QuestionKind.PREDICATE:
        return Probability(question=question.name, p=0.5)
    share = 1 / len(question.options)
    return Distribution(
        question=question.name, probabilities=dict.fromkeys(question.options, share)
    )


@pytest.fixture
def narrow() -> NarrowKeys:
    return NarrowKeys()
