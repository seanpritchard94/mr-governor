"""The ``DecisionClient`` port: typed questions in, probabilities out (architecture 7.3).

A decision never grants anything (principle 3). Turning a probability into
an action is a ``DecisionPolicy``'s job (Phase 5), not the client's and not
the caller's inline code. Questions are data: named, versioned and reviewed
like prompts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from governor_core.fail_mode import FailMode
from governor_core.registry import Port

__all__ = [
    "DECISIONS_PORT",
    "Answer",
    "DecisionClient",
    "DecisionInput",
    "Distribution",
    "Probability",
    "Question",
    "QuestionKind",
    "Refused",
    "StubDecisionClient",
]


class QuestionKind(StrEnum):
    PREDICATE = "predicate"
    """The probability that a condition holds. Answered by a :class:`Probability`."""
    CHOICE = "choice"
    """A distribution over caller-supplied options. Answered by a :class:`Distribution`."""
    SCORE = "score"
    """A position on ordered levels. Answered by a :class:`Distribution` over the levels."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Question(_Frozen):
    """One typed question. ``options`` are the choices or the levels, in order."""

    name: str = Field(pattern=r"^[a-z][a-z0-9_.-]*$")
    version: PositiveInt
    kind: QuestionKind
    instructions: str = Field(min_length=1)
    options: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _options_fit_kind(self) -> Self:
        if self.kind is QuestionKind.PREDICATE and self.options:
            raise ValueError("a predicate question has no options")
        if self.kind is not QuestionKind.PREDICATE and len(self.options) < 2:
            raise ValueError(f"a {self.kind.value} question needs at least two options")
        if len(set(self.options)) != len(self.options):
            raise ValueError("a question's options must be distinct")
        return self


class DecisionInput(_Frozen):
    """The content a question is asked about. Send an excerpt, not a whole transcript."""

    text: str


class Probability(_Frozen):
    kind: Literal["probability"] = "probability"
    question: str
    p: float = Field(ge=0.0, le=1.0)


class Distribution(_Frozen):
    kind: Literal["distribution"] = "distribution"
    question: str
    probabilities: Mapping[str, Annotated[float, Field(ge=0.0, le=1.0)]]

    @model_validator(mode="after")
    def _sums_to_one(self) -> Self:
        if not math.isclose(sum(self.probabilities.values()), 1.0, abs_tol=1e-6):
            raise ValueError("a distribution's probabilities must sum to 1")
        return self


class Refused(_Frozen):
    """The model declined, or the gateway could not translate the request (a 502)."""

    kind: Literal["refused"] = "refused"
    question: str
    reason: str = ""


type Answer = Annotated[Probability | Distribution | Refused, Field(discriminator="kind")]


@runtime_checkable
class DecisionClient(Protocol):
    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        """One answer per question, in the same order."""
        ...


class StubDecisionClient:
    """Returns scripted answers by question name, and :class:`Refused` for the rest."""

    def __init__(self, answers: Mapping[str, Answer] | None = None) -> None:
        self._answers = dict(answers or {})

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        return tuple(
            self._answers.get(q.name) or Refused(question=q.name, reason="unscripted")
            for q in questions
        )


DECISIONS_PORT = Port[DecisionClient](name="decisions", fail_mode=FailMode.CLOSED)
"""Guards depend on it. Each use's own fallback chain (decision model, LLM judge,
then the use's fail mode) applies at call time, not at startup."""
