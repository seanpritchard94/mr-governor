"""The ``DecisionClient`` port: typed questions in, probabilities out (architecture 7.3).

A decision never grants anything (principle 3). Turning a probability into
an action is a ``DecisionPolicy``'s job (Phase 5), not the client's and not
the caller's inline code. Questions are data: named, versioned and reviewed
like prompts.

Failures are typed, so a fallback chain (plan 5.2) and a circuit breaker can
match on them without knowing the vendor (decision record 0004):

- :class:`DecisionRequestError`: the request itself is wrong (a caller or
  configuration bug, such as an unknown model or a malformed question). It
  says nothing about the dependency's health, so it does not trip a breaker.
- :class:`DecisionUnavailableError`: the dependency could not answer (a
  timeout, an unreachable gateway, a rate limit, an overloaded provider, an
  answer the gateway could not translate). It trips the breaker and takes the
  use's fallback.

A refusal is neither: it is an answer, :class:`Refused`, inside a successful
reply.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Literal, Protocol, Self, runtime_checkable

from pydantic import Field, PositiveInt, model_validator

from governor_core.fail_mode import FailMode
from governor_core.registry import Port
from governor_core.types.base import FrozenModel

__all__ = [
    "DECISIONS_PORT",
    "Answer",
    "DecisionClient",
    "DecisionError",
    "DecisionInput",
    "DecisionRequestError",
    "DecisionUnavailableError",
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


class Question(FrozenModel):
    """One typed question. ``options`` are the choices, or a score's levels from lowest to highest.

    Questions are data, kept in a ``QuestionCatalog`` (``governor_core.questions``).
    """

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

    @property
    def ref(self) -> str:
        """``name@v<version>``: how spans and calibration records name this question."""
        return f"{self.name}@v{self.version}"


class DecisionInput(FrozenModel):
    """The content a question is asked about. Send an excerpt, not a whole transcript."""

    text: str


class Probability(FrozenModel):
    kind: Literal["probability"] = "probability"
    question: str
    p: float = Field(ge=0.0, le=1.0)


class Distribution(FrozenModel):
    kind: Literal["distribution"] = "distribution"
    question: str
    probabilities: Mapping[str, Annotated[float, Field(ge=0.0, le=1.0)]]

    @model_validator(mode="after")
    def _sums_to_one(self) -> Self:
        if not math.isclose(sum(self.probabilities.values()), 1.0, abs_tol=1e-6):
            raise ValueError("a distribution's probabilities must sum to 1")
        return self


class Refused(FrozenModel):
    """The model declined to answer this question, inside a successful reply.

    Only a decision API that can refuse returns one (OpenAI's, per question).
    A gateway that cannot translate an upstream answer (agentgateway's
    ``text/plain`` 502) is a :class:`DecisionUnavailableError`, not a refusal
    (decision record 0004).
    """

    kind: Literal["refused"] = "refused"
    question: str
    reason: str = ""


type Answer = Annotated[Probability | Distribution | Refused, Field(discriminator="kind")]


class DecisionError(Exception):
    """A decision call failed: no answers came back.

    ``status`` is the HTTP status, if a reply came. ``request_id`` is the
    provider's request id, if the reply carried one, so the call can be
    traced to the provider's own record.
    """

    def __init__(
        self, message: str, *, status: int | None = None, request_id: str | None = None
    ) -> None:
        self.status = status
        self.request_id = request_id
        super().__init__(message)


class DecisionRequestError(DecisionError):
    """The request is wrong (a caller or configuration bug). Does not trip a breaker."""


class DecisionUnavailableError(DecisionError):
    """The dependency could not answer. Trips the breaker; take the use's fallback."""


@runtime_checkable
class DecisionClient(Protocol):
    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        """One answer per question, in the same order.

        Raises :class:`DecisionRequestError` or
        :class:`DecisionUnavailableError` when no answers came back.
        """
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
