"""The decision fallback chain (architecture 7.3 and 8, plan 5.2): Chain of Responsibility.

:class:`DecisionFallback` is itself a ``DecisionClient``. It asks its links in
order (by default the decision model, then the LLM judge) and returns the
first answers it gets. A link that could not answer, because the dependency is
down (:class:`~governor_core.ports.decisions.DecisionUnavailableError`), its
breaker is open (:class:`~governor_core.decorators.CircuitOpenError`) or a
``Timeout`` decorator cancelled it
(:class:`~governor_core.decorators.PortTimeoutError`), passes the question to
the next link. When every link has failed, the use's fail mode applies:

- ``FailMode.CLOSED`` raises :class:`DecisionFallbackExhaustedError`, a
  ``DecisionUnavailableError`` that holds each link's error, so a guard that
  cannot get an answer blocks.
- ``FailMode.OPEN`` answers every question with
  :class:`~governor_core.ports.decisions.Refused` marked ``fail_open`` (with
  the reason :data:`FAIL_OPEN_REASON`), so an advisory use carries on and its
  policy sees that nothing answered (:func:`is_fail_open`). The mark is a
  field no adapter sets, so a model cannot forge it through its reason text.

A :class:`~governor_core.ports.decisions.DecisionRequestError` does not fall
back: it means the request or the configuration is wrong (an unknown model, a
malformed question, an input the model will not take), which the next link
would only hide, at a higher price per call. It propagates whatever the fail
mode, so the bug surfaces (review queue, 5.2). Any other exception is a bug
and propagates too.

A ``Refused`` answer from a link is an answer, not a failure: the chain
returns it. Whether a refusal escalates to the judge is the use's
``DecisionPolicy`` (plan 5.4), not the chain.

Wrap each link in its own ``Monitoring`` decorator, so each attempt is its own
``DECISION`` span with its own model and request id. The chain records, on
the span of a monitored call around it, which link answered
(:attr:`~governor_core.telemetry.DecisionAttr.SOURCE`) and which links failed
first (:attr:`~governor_core.telemetry.DecisionAttr.FALLBACK_FROM`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from governor_core.decorators.circuit import CircuitOpenError
from governor_core.decorators.monitoring import annotate_call_span
from governor_core.decorators.timeout import PortTimeoutError
from governor_core.fail_mode import FailMode
from governor_core.ports.decisions import (
    Answer,
    DecisionClient,
    DecisionInput,
    DecisionUnavailableError,
    Question,
    Refused,
)
from governor_core.telemetry import DecisionAttr

__all__ = [
    "FAIL_MODE_SOURCE",
    "FAIL_OPEN_REASON",
    "DecisionFallback",
    "DecisionFallbackExhaustedError",
    "FallbackLink",
    "SourcedAnswers",
    "falls_back",
    "is_fail_open",
]

FAIL_OPEN_REASON: Final = "fail-open: no decision source could answer"
"""The reason on every :class:`Refused` a fail-open chain returns when all its links failed.

For people reading spans; code tells a stand-in by ``Refused.fail_open``."""

FAIL_MODE_SOURCE: Final = "fail_mode"
"""The :attr:`DecisionAttr.SOURCE` value when no link answered and the fail mode applied."""


def falls_back(error: BaseException) -> bool:
    """Whether ``error`` passes the question to the next link: the dependency could not answer."""
    return isinstance(error, DecisionUnavailableError | CircuitOpenError | PortTimeoutError)


def is_fail_open(answer: Answer) -> bool:
    """Whether ``answer`` is a fail-open chain's stand-in, not a model's answer."""
    return isinstance(answer, Refused) and answer.fail_open


@dataclass(frozen=True, slots=True)
class FallbackLink:
    """One link of the chain. ``name`` labels it on spans and in errors (``decisions-api``)."""

    name: str
    client: DecisionClient


@dataclass(frozen=True, slots=True)
class SourcedAnswers:
    """The chain's answers and the link that gave them (:data:`FAIL_MODE_SOURCE` if none did).

    A ``DecisionPolicy`` needs the source to pick the calibration record for
    the model that answered (plan 5.4): a judge's probabilities are not read
    against a decision model's thresholds.
    """

    source: str
    answers: tuple[Answer, ...]
    fallback_from: tuple[str, ...] = ()


class DecisionFallbackExhaustedError(DecisionUnavailableError):
    """Every link failed and the use fails closed. ``errors`` holds each link's error, in order."""

    def __init__(self, errors: Sequence[tuple[str, BaseException]]) -> None:
        self.errors = tuple(errors)
        detail = "; ".join(f"{name}: {type(e).__name__}: {e}" for name, e in self.errors)
        last = self.errors[-1][1] if self.errors else None
        super().__init__(
            f"no decision source could answer ({detail})",
            status=getattr(last, "status", None),
            request_id=getattr(last, "request_id", None),
        )


class DecisionFallback:
    """Asks each link in turn; the first that answers wins. A ``DecisionClient``."""

    def __init__(
        self,
        links: Sequence[FallbackLink],
        *,
        fail_mode: FailMode,
        is_fallback: Callable[[BaseException], bool] = falls_back,
    ) -> None:
        if not links:
            raise ValueError("a decision fallback chain needs at least one link")
        names = [link.name for link in links]
        if len(set(names)) != len(names):
            raise ValueError(f"fallback link names must be distinct: {names}")
        self._links = tuple(links)
        self._fail_mode = fail_mode
        self._is_fallback = is_fallback

    @property
    def fail_mode(self) -> FailMode:
        return self._fail_mode

    @property
    def links(self) -> tuple[str, ...]:
        return tuple(link.name for link in self._links)

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        return (await self.decide_sourced(input, questions)).answers

    async def decide_sourced(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> SourcedAnswers:
        """As :meth:`decide`, and which link answered."""
        if not questions:
            return SourcedAnswers(source=FAIL_MODE_SOURCE, answers=())
        failed: list[tuple[str, BaseException]] = []
        for link in self._links:
            try:
                answers = await link.client.decide(input, questions)
            except Exception as exc:
                if not self._is_fallback(exc):
                    raise
                failed.append((link.name, exc))
                continue
            self._annotate(link.name, failed)
            return SourcedAnswers(
                source=link.name,
                answers=answers,
                fallback_from=tuple(name for name, _ in failed),
            )
        self._annotate(FAIL_MODE_SOURCE, failed)
        if self._fail_mode is FailMode.CLOSED:
            raise DecisionFallbackExhaustedError(failed)
        return SourcedAnswers(
            source=FAIL_MODE_SOURCE,
            answers=tuple(
                Refused(question=q.name, reason=FAIL_OPEN_REASON, fail_open=True) for q in questions
            ),
            fallback_from=tuple(name for name, _ in failed),
        )

    @staticmethod
    def _annotate(source: str, failed: Sequence[tuple[str, BaseException]]) -> None:
        annotate_call_span(
            {
                DecisionAttr.SOURCE: source,
                DecisionAttr.FALLBACK_FROM: [name for name, _ in failed],
            }
        )
