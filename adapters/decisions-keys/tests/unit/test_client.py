"""The decorator renames questions on the wire and back, and refuses what it cannot rename."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING

import httpx2
import pytest

from governor_core.model_catalog import load_model_catalog
from governor_core.ports.decisions import (
    Answer,
    DecisionInput,
    DecisionRequestError,
    DecisionUnavailableError,
    Distribution,
    Probability,
    Question,
    QuestionKind,
)
from governor_decisions_api.client import DecisionsApiClient
from governor_decisions_keys.client import MAX_KEY_LENGTH, SafeKeyDecisionClient, wire_key

if TYPE_CHECKING:
    from tests.conftest import NarrowKeys

INPUT = DecisionInput(text="The phase met its exit criteria.")
JUSTIFIED = Question(
    name="transition.justified", version=1, kind=QuestionKind.PREDICATE, instructions="Met?"
)
NEXT = Question(
    name="transition.next",
    version=1,
    kind=QuestionKind.CHOICE,
    instructions="Which?",
    options=("a", "b"),
)
CATALOG = Path(__file__).resolve().parents[4] / "infra" / "decisions" / "model-catalog.yaml"


def _ask(client: SafeKeyDecisionClient, *questions: Question) -> tuple[Answer, ...]:
    return asyncio.run(client.decide(INPUT, questions))


def test_a_wire_key_keeps_letters_digits_underscores_and_hyphens() -> None:
    assert wire_key("transition.justified") == "transition_justified"
    assert wire_key("memory.durable-specific") == "memory_durable-specific"
    assert wire_key("plain_name-1") == "plain_name-1"


def test_the_wrapped_client_sees_keys_and_the_caller_sees_names(narrow: NarrowKeys) -> None:
    answers = _ask(SafeKeyDecisionClient(narrow), JUSTIFIED, NEXT)
    assert narrow.asked == [("transition_justified", "transition_next")]
    assert answers == (
        Probability(question="transition.justified", p=0.5),
        Distribution(question="transition.next", probabilities={"a": 0.5, "b": 0.5}),
    )


def test_without_the_decorator_the_narrow_vendor_refuses(narrow: NarrowKeys) -> None:
    with pytest.raises(DecisionRequestError, match="not"):
        asyncio.run(narrow.decide(INPUT, (JUSTIFIED,)))


def test_names_that_share_a_key_or_are_too_long_fail_before_any_call(narrow: NarrowKeys) -> None:
    twin = JUSTIFIED.model_copy(update={"name": "transition_justified"})
    with pytest.raises(DecisionRequestError, match="share a wire key"):
        _ask(SafeKeyDecisionClient(narrow), JUSTIFIED, twin)
    long = JUSTIFIED.model_copy(update={"name": "q" * (MAX_KEY_LENGTH + 1)})
    with pytest.raises(DecisionRequestError, match="longer than"):
        _ask(SafeKeyDecisionClient(narrow), long)
    assert narrow.asked == []


class _Wrong:
    def __init__(self, answers: tuple[Answer, ...]) -> None:
        self._answers = answers

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        return self._answers


def test_a_wrapped_reply_that_does_not_fit_the_keys_is_unavailable() -> None:
    with pytest.raises(DecisionUnavailableError, match="2 questions"):
        _ask(SafeKeyDecisionClient(_Wrong(())), JUSTIFIED, NEXT)
    unkeyed = (Probability(question="transition.justified", p=0.9),)
    with pytest.raises(DecisionUnavailableError, match="where 'transition_justified'"):
        _ask(SafeKeyDecisionClient(_Wrong(unkeyed)), JUSTIFIED)


def test_through_the_decisions_api_adapter_the_wire_carries_keys() -> None:
    """The real request body, as the gateway would get it, names each question by its key."""
    sent: list[tuple[object, list[object]]] = []

    def gateway(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append((body["model"], [q["name"] for q in body["questions"]]))
        answers = [
            {"type": "predicate", "name": q["name"], "probability": 0.8} for q in body["questions"]
        ]
        return httpx2.Response(
            200,
            json={
                "model": "google/gemini-decision-2-20261215",
                "answers": answers,
                "usage": {"input_tokens": 90, "output_tokens": 0},
            },
        )

    inner = DecisionsApiClient(
        "https://gateway.invalid:4443",
        httpx2.AsyncClient(transport=httpx2.MockTransport(gateway)),
        model="gemini-decision-2",
        catalog=load_model_catalog(CATALOG),
    )
    answers = _ask(SafeKeyDecisionClient(inner), JUSTIFIED)
    assert sent == [("gemini-decision-2", ["transition_justified"])]
    assert answers == (Probability(question="transition.justified", p=0.8),)
