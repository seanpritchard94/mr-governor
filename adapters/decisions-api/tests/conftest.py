"""A Decisions API stand-in for the adapter's tests: answers like agentgateway's LLM listener.

Tests get it through the ``fake`` fixture (:class:`FakeGateway`).

Its success replies follow the OpenAI Decisions reference (answers in order,
choice and score probabilities as lists) and its failures follow what spike
S4 measured through agentgateway v1.8.1 (decision record 0004).
"""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx2
import pytest

from governor_core.model_catalog import default_model_catalog
from governor_core.types.json import JsonObject, JsonValue
from governor_decisions_api.client import DecisionsApiClient

__all__ = ["MODEL", "REQUEST_ID", "FakeGateway", "answering", "client", "even_answers", "status"]

MODEL = "jev-1.16.0"
REQUEST_ID = "ts-req-123"

type Handler = Callable[[httpx2.Request], httpx2.Response]


def _options(question: dict[str, JsonValue], field: str, key: str) -> list[str]:
    items = question[field]
    assert isinstance(items, list)
    options: list[str] = []
    for item in items:
        assert isinstance(item, dict)
        value = item[key]
        assert isinstance(value, str)
        options.append(value)
    return options


def even_answers(sent: JsonObject) -> list[JsonValue]:
    """A fitting answer for every question sent: 0.5, or an even spread."""
    answers: list[JsonValue] = []
    questions = sent["questions"]
    assert isinstance(questions, list)
    for question in questions:
        assert isinstance(question, dict)
        kind, name = question["type"], question["name"]
        if kind == "predicate":
            answers.append({"type": "predicate", "name": name, "probability": 0.5})
        elif kind == "choice":
            choices = _options(question, "choices", "value")
            share = 1 / len(choices)
            answers.append(
                {
                    "type": "choice",
                    "name": name,
                    "choice": choices[0],
                    "confidence": share,
                    "probabilities": [{"value": c, "probability": share} for c in choices],
                }
            )
        else:
            levels = _options(question, "levels", "label")
            share = 1 / len(levels)
            answers.append(
                {
                    "type": "score",
                    "name": name,
                    "score": 0.0,
                    "confidence": share,
                    "probabilities": [
                        {"label": label, "probability": share, "value": i}
                        for i, label in enumerate(levels)
                    ],
                }
            )
    return answers


def answering(
    answers: Callable[[JsonObject], list[JsonValue]] = even_answers,
    *,
    model: str = MODEL,
    seen: list[httpx2.Request] | None = None,
) -> Handler:
    """A handler that answers with ``answers(sent body)``, as through the gateway."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        if seen is not None:
            seen.append(request)
        sent = json.loads(request.content)
        return httpx2.Response(
            200,
            json={
                "model": model,
                "answers": answers(sent),
                "usage": {"input_tokens": 2000, "output_tokens": 42, "total_tokens": 2042},
            },
            headers={"x-typesafe-request-id": REQUEST_ID},
        )

    return handle


def status(code: int, body: str, content_type: str, *, request_id: bool = False) -> Handler:
    """A handler that fails with ``code``."""
    headers = {"content-type": content_type}
    if request_id:
        headers["x-typesafe-request-id"] = REQUEST_ID

    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(code, content=body.encode(), headers=headers)

    return handle


def client(handler: Handler, *, timeout_seconds: float = 1.0) -> DecisionsApiClient:
    transport = httpx2.MockTransport(handler)
    return DecisionsApiClient(
        "https://gateway.invalid:4443",
        httpx2.AsyncClient(transport=transport),
        model=MODEL,
        timeout_seconds=timeout_seconds,
        catalog=default_model_catalog(),
    )


class FakeGateway:
    """The helpers above, as one fixture."""

    model = MODEL
    request_id = REQUEST_ID
    even_answers = staticmethod(even_answers)
    answering = staticmethod(answering)
    status = staticmethod(status)
    client = staticmethod(client)


@pytest.fixture
def fake() -> FakeGateway:
    return FakeGateway()
