"""The core's question catalog asked of Jev through a real agentgateway (paid, on demand).

Skipped unless ``MRG_DECISIONS_LIVE_URL`` is set, as in ``test_live_gateway``.
It proves that every core question, as the catalog ships it, goes over the
wire and comes back as an answer that fits it. It asserts nothing about the
probabilities: thresholds are calibrated per question version (plan 5.4).
One call per question (three calls, well under $0.01).
"""

from __future__ import annotations

import asyncio
import os

import httpx2
import pytest

from governor_core.ports.decisions import Answer, DecisionInput
from governor_core.questions import core_question_catalog
from governor_decisions_api.client import DecisionsApiClient
from governor_testkit.decisions import answer_fits

URL = os.environ.get("MRG_DECISIONS_LIVE_URL", "").strip()
pytestmark = pytest.mark.skipif(not URL, reason="MRG_DECISIONS_LIVE_URL is not set")

VISIT = DecisionInput(
    text=(
        "Phase: Collect (gather notes on the topic). Exit criteria: every fact on the topic "
        "is noted.\nTool calls: notes/add_note(fact 1) -> ok; notes/add_note(fact 2) -> ok; "
        "notes/list_notes() -> 2 notes.\nReasoning: both facts are noted.\n"
        "Transition chosen: success -> Write."
    )
)
MEMORY_ITEM = DecisionInput(
    text="The ds-tools target_encode tool fails on columns with more than 10,000 categories; "
    "hash-encode them instead."
)


def test_every_core_question_gets_an_answer_that_fits_it() -> None:
    catalog = core_question_catalog()
    inputs = {"memory.durable-specific": MEMORY_ITEM}

    async def ask() -> list[tuple[str, Answer]]:
        # One loop and one client for every call: the pool belongs to the loop.
        client = DecisionsApiClient(
            URL, httpx2.AsyncClient(), model="jev-1.16.0", timeout_seconds=5.0
        )
        answers = []
        for question in catalog.questions:
            [answer] = await client.decide(inputs.get(question.name, VISIT), (question,))
            answers.append((question.ref, answer))
        return answers

    answers = asyncio.run(ask())
    for (ref, answer), question in zip(answers, catalog.questions, strict=True):
        assert answer_fits(answer, question), (ref, answer)
