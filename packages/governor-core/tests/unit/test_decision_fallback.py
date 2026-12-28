"""The decision fallback chain (plan 5.2): which errors pass on, and the use's fail mode."""

from __future__ import annotations

import asyncio

import pytest

from governor_core.decorators import (
    FAIL_OPEN_REASON,
    CircuitOpenError,
    DecisionFallback,
    DecisionFallbackExhaustedError,
    FallbackLink,
    PortCall,
    PortTimeoutError,
    falls_back,
    is_fail_open,
)
from governor_core.fail_mode import FailMode
from governor_core.ports.decisions import (
    Answer,
    DecisionClient,
    DecisionInput,
    DecisionRequestError,
    DecisionUnavailableError,
    Probability,
    Question,
    QuestionKind,
    Refused,
    StubDecisionClient,
)

Q = Question(name="q", version=1, kind=QuestionKind.PREDICATE, instructions="Yes?")
INPUT = DecisionInput(text="t")
CALL = PortCall("decisions", "decide")


class _Raising:
    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls = 0

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        self.calls += 1
        raise self.error


def _decide(client: DecisionClient) -> tuple[Answer, ...]:
    return asyncio.run(client.decide(INPUT, (Q,)))


def _answering(p: float) -> StubDecisionClient:
    return StubDecisionClient({"q": Probability(question="q", p=p)})


def test_the_chain_is_a_decision_client_and_the_first_answer_wins() -> None:
    second = _Raising(AssertionError("never asked"))
    chain = DecisionFallback(
        [FallbackLink("a", _answering(0.2)), FallbackLink("b", second)], fail_mode=FailMode.CLOSED
    )
    assert isinstance(chain, DecisionClient)
    assert chain.links == ("a", "b")
    assert _decide(chain) == (Probability(question="q", p=0.2),)
    assert second.calls == 0


@pytest.mark.parametrize(
    "error",
    [
        DecisionUnavailableError("HTTP 502", status=502),
        CircuitOpenError(CALL),
        PortTimeoutError(CALL, 1.0),
    ],
)
def test_an_unavailable_link_passes_the_question_on(error: Exception) -> None:
    assert falls_back(error)
    chain = DecisionFallback(
        [FallbackLink("a", _Raising(error)), FallbackLink("b", _answering(0.7))],
        fail_mode=FailMode.CLOSED,
    )
    assert _decide(chain) == (Probability(question="q", p=0.7),)


@pytest.mark.parametrize("fail_mode", [FailMode.CLOSED, FailMode.OPEN])
@pytest.mark.parametrize(
    "error", [DecisionRequestError("HTTP 404", status=404), RuntimeError("a bug")]
)
def test_a_request_error_or_a_bug_propagates_whatever_the_fail_mode(
    error: Exception, fail_mode: FailMode
) -> None:
    assert not falls_back(error)
    second = _Raising(AssertionError("never asked"))
    chain = DecisionFallback(
        [FallbackLink("a", _Raising(error)), FallbackLink("b", second)], fail_mode=fail_mode
    )
    with pytest.raises(type(error)) as caught:
        _decide(chain)
    assert caught.value is error
    assert second.calls == 0


def test_a_refusal_is_an_answer_not_a_failure() -> None:
    second = _Raising(AssertionError("never asked"))
    chain = DecisionFallback(
        [FallbackLink("a", StubDecisionClient()), FallbackLink("b", second)],
        fail_mode=FailMode.CLOSED,
    )
    (answer,) = _decide(chain)
    assert isinstance(answer, Refused)
    assert not is_fail_open(answer)
    # Only the field marks a stand-in: the reason text alone does not.
    assert not is_fail_open(Refused(question="q", reason=FAIL_OPEN_REASON))


def test_fail_closed_raises_with_every_link_error() -> None:
    first = DecisionUnavailableError("timed out")
    last = DecisionUnavailableError("HTTP 503", status=503, request_id="r-1")
    chain = DecisionFallback(
        [FallbackLink("a", _Raising(first)), FallbackLink("b", _Raising(last))],
        fail_mode=FailMode.CLOSED,
    )
    with pytest.raises(DecisionFallbackExhaustedError) as caught:
        _decide(chain)
    assert isinstance(caught.value, DecisionUnavailableError)
    assert caught.value.errors == (("a", first), ("b", last))
    assert (caught.value.status, caught.value.request_id) == (503, "r-1")
    assert "a: DecisionUnavailableError: timed out" in str(caught.value)


def test_fail_open_refuses_every_question_with_the_fail_open_reason() -> None:
    other = Question(
        name="r", version=1, kind=QuestionKind.CHOICE, instructions="?", options=("x", "y")
    )
    chain = DecisionFallback(
        [FallbackLink("a", _Raising(CircuitOpenError(CALL)))], fail_mode=FailMode.OPEN
    )
    answers = asyncio.run(chain.decide(INPUT, (Q, other)))
    assert answers == (
        Refused(question="q", reason=FAIL_OPEN_REASON, fail_open=True),
        Refused(question="r", reason=FAIL_OPEN_REASON, fail_open=True),
    )
    assert all(is_fail_open(a) for a in answers)


def test_no_questions_asks_no_link() -> None:
    link = _Raising(AssertionError("never asked"))
    chain = DecisionFallback([FallbackLink("a", link)], fail_mode=FailMode.CLOSED)
    assert asyncio.run(chain.decide(INPUT, ())) == ()
    assert link.calls == 0


def test_a_chain_needs_distinct_links() -> None:
    with pytest.raises(ValueError, match="at least one"):
        DecisionFallback([], fail_mode=FailMode.CLOSED)
    with pytest.raises(ValueError, match="distinct"):
        DecisionFallback(
            [FallbackLink("a", StubDecisionClient()), FallbackLink("a", StubDecisionClient())],
            fail_mode=FailMode.OPEN,
        )


def test_decide_sourced_names_the_link_that_answered() -> None:
    chain = DecisionFallback(
        [
            FallbackLink("decisions-api", _Raising(DecisionUnavailableError("down"))),
            FallbackLink("llm-judge", _answering(0.4)),
        ],
        fail_mode=FailMode.OPEN,
    )
    sourced = asyncio.run(chain.decide_sourced(INPUT, (Q,)))
    assert sourced.source == "llm-judge"
    assert sourced.fallback_from == ("decisions-api",)
    assert sourced.answers == (Probability(question="q", p=0.4),)


def test_decide_sourced_names_the_fail_mode_when_nothing_answered() -> None:
    chain = DecisionFallback(
        [FallbackLink("decisions-api", _Raising(DecisionUnavailableError("down")))],
        fail_mode=FailMode.OPEN,
    )
    sourced = asyncio.run(chain.decide_sourced(INPUT, (Q,)))
    assert sourced.source == "fail_mode"
    assert sourced.fallback_from == ("decisions-api",)
    assert all(is_fail_open(a) for a in sourced.answers)
