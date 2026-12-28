"""Helpers for the judge's tests: a scripted chat model that answers like the judge is told to.

Tests get them through the ``kit`` fixture (:class:`JudgeKit`).

The judge talks to a ``ModelClient``; here that is the testkit's
:class:`~governor_testkit.scripted_llm.ScriptedModelClient`, so the tests
need no network and no key.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from decimal import Decimal

import pytest

from governor_core.ports.model import ModelRequest
from governor_core.types.cost import Cost, Usage
from governor_core.types.json import JsonValue
from governor_core.types.messages import Section
from governor_decisions_llm_judge.client import LlmJudgeDecisionClient
from governor_testkit.scripted_llm import ScriptedModelClient, ScriptStep, Turn, say

__all__ = ["COST", "USAGE", "JudgeKit", "asked", "even", "fitting", "judge", "reply"]

USAGE = Usage(input_tokens=400, output_tokens=60)
COST = Cost(usd=Decimal("0.00007"), usage=USAGE)


def asked(request: ModelRequest) -> list[dict[str, JsonValue]]:
    """The questions the judge put in ``request``, as it sent them."""
    for block in request.messages[0].content:
        if isinstance(block, Section) and block.key == "questions":
            questions = json.loads(block.text.removeprefix("Questions:\n"))
            assert isinstance(questions, list)
            return questions
    raise AssertionError("the request has no questions section")


def even(question: dict[str, JsonValue]) -> JsonValue:
    """A fitting answer: 0.5, or an even spread over the options."""
    options = question.get("choices") or question.get("levels")
    if options is None:
        return {"name": question["name"], "probability": 0.5}
    assert isinstance(options, list)
    return {
        "name": question["name"],
        "probabilities": {str(o): 1 / len(options) for o in options},
    }


def reply(answers: list[JsonValue] | str) -> Turn:
    """A turn whose text is ``answers`` as the judge's JSON object (or the raw text given)."""
    text = answers if isinstance(answers, str) else json.dumps({"answers": answers})
    return say(text, usage=USAGE, cost=COST)


def fitting(
    answer: Callable[[dict[str, JsonValue]], JsonValue] = even,
) -> Callable[[ModelRequest], Turn]:
    """A step that answers every question the request asks with ``answer``."""
    return lambda request: reply([answer(q) for q in asked(request)])


def judge(
    *steps: ScriptStep, timeout_seconds: float = 15.0
) -> tuple[LlmJudgeDecisionClient, ScriptedModelClient]:
    """A judge over a scripted model, and the model, to see what the judge sent."""
    model = ScriptedModelClient(steps)
    return LlmJudgeDecisionClient(model, timeout_seconds=timeout_seconds), model


class JudgeKit:
    """The helpers above, as one fixture."""

    usage = USAGE
    cost = COST
    asked = staticmethod(asked)
    even = staticmethod(even)
    reply = staticmethod(reply)
    fitting = staticmethod(fitting)
    judge = staticmethod(judge)


@pytest.fixture
def kit() -> JudgeKit:
    return JudgeKit()
