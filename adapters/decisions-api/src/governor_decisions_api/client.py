"""``DecisionClient`` over the Decisions API, through the LLM gateway (plan 5.1).

The client posts ``/v1/decisions`` in the OpenAI Decisions shape to the
gateway's LLM listener. The gateway holds the provider key and, for Jev,
translates to TypeSafe's native SystemOne format with its ``typesafe`` preset
(decision record 0004). The client never speaks SystemOne and holds no key
(architecture principle 1).

Translation at the boundary:

- **Questions.** A predicate goes as ``{type, name, instructions}``, a choice
  with ``choices: [{value}]`` and a score with ``levels: [{label}]``, from the
  question's options in order. Answers are matched back to questions by name.
- **Answers.** A predicate's ``probability`` becomes a :class:`Probability`.
  A choice's or a score's ``probabilities`` list becomes a
  :class:`Distribution` over the question's options; an option the reply
  leaves out gets 0, and the rest are renormalized when their sum is off by
  rounding (up to :data:`SUM_TOLERANCE`). A ``refusal`` answer becomes
  :class:`Refused`. Anything else, an answer for a question not asked, or a
  missing answer, is an unreadable reply.
- **Failures** (decision record 0004, Consequences). A status in
  :data:`REQUEST_ERROR_STATUSES` is a :class:`DecisionRequestError`: the
  request or the configuration is wrong, so it does not trip a breaker. Every
  other non-2xx status, a timeout, a transport error and an unreadable reply
  is a :class:`DecisionUnavailableError`, which trips it. That includes the
  gateway's ``text/plain`` 502 ``failed to process LLM response``, which is an
  answer it could not translate, not a refusal: Jev cannot refuse.
- **Timeout.** One deadline over the whole call, connection included
  (``timeout_seconds``; the guard path's is 1 s, about four times the
  measured p99).
- **Cost.** Metered inline from the model catalog, the only price list. The
  configured model must be a catalog ``decisions`` model, checked when the
  client is built, so a model it cannot price never gets a call.
- **Telemetry.** Under a monitored call (the ``Monitoring`` decorator with
  ``SpanKind.DECISION``), the client adds the model it named, the model that
  answered, the provider's request id (``x-typesafe-request-id``), the HTTP
  status, the usage, the cost and the refused questions to the call's span.
- **No retries.** Retries, failover and rate limits belong to the gateway
  (architecture 7.4 and 8).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Literal

import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from governor_core.decorators.monitoring import annotate_call_span
from governor_core.model_catalog import (
    ModelCatalog,
    ModelEntry,
    ModelKind,
    default_model_catalog,
)
from governor_core.ports.decisions import (
    Answer,
    DecisionError,
    DecisionInput,
    DecisionRequestError,
    DecisionUnavailableError,
    Distribution,
    Probability,
    Question,
    QuestionKind,
    Refused,
)
from governor_core.telemetry import DecisionAttr
from governor_core.types.cost import Usage
from governor_core.types.json import JsonObject, JsonValue

__all__ = [
    "GUARD_TIMEOUT_SECONDS",
    "REQUEST_ERROR_STATUSES",
    "REQUEST_ID_HEADERS",
    "SUM_TOLERANCE",
    "DecisionsApiClient",
]

GUARD_TIMEOUT_SECONDS: Final = 1.0
"""The guard path's timeout (decision record 0004: about four times the measured p99)."""

REQUEST_ERROR_STATUSES: Final = frozenset({400, 404, 413, 415, 422})
"""Statuses that mean the request or the configuration is wrong (decision record 0004)."""

REQUEST_ID_HEADERS: Final = ("x-typesafe-request-id", "x-request-id")
"""Provider request-id headers, first match wins. The gateway passes upstream headers through."""

SUM_TOLERANCE: Final = 0.02
"""How far a distribution's reported probabilities may sum from 1 before the reply is unreadable."""

_UNTRANSLATABLE = "failed to process LLM response"
"""agentgateway's fixed ``text/plain`` 502 body for an upstream answer it cannot parse."""


# ----- the reply, as the Decisions API sends it -------------------------------------


class _Wire(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _ChoiceProbability(_Wire):
    value: str | bool
    probability: float = Field(ge=0.0, le=1.0)


class _LevelProbability(_Wire):
    label: str
    probability: float = Field(ge=0.0, le=1.0)


class _PredicateAnswer(_Wire):
    type: Literal["predicate"]
    name: str | None = None
    probability: float = Field(ge=0.0, le=1.0)


class _ChoiceAnswer(_Wire):
    type: Literal["choice"]
    name: str | None = None
    probabilities: list[_ChoiceProbability]


class _ScoreAnswer(_Wire):
    type: Literal["score"]
    name: str | None = None
    probabilities: list[_LevelProbability]


class _RefusalAnswer(_Wire):
    type: Literal["refusal"]
    name: str | None = None


type _WireAnswer = _PredicateAnswer | _ChoiceAnswer | _ScoreAnswer | _RefusalAnswer


class _WireUsage(_Wire):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class _WireDecision(_Wire):
    model: str | None = None
    answers: list[
        Annotated[
            _PredicateAnswer | _ChoiceAnswer | _ScoreAnswer | _RefusalAnswer,
            Field(discriminator="type"),
        ]
    ]
    usage: _WireUsage = _WireUsage()


class _WireError(_Wire):
    class Detail(_Wire):
        message: str = ""

    error: Detail | None = None
    detail: Detail | str | None = None
    """TypeSafe's errors, passed through: ``{"detail": {"error_type", "message"}}``."""


# ----- the client ------------------------------------------------------------------------


class DecisionsApiClient:
    """Asks one Decisions API request per ``decide`` call. Safe to call concurrently.

    ``base_url`` is the LLM listener's (for example ``https://agentgateway:4443``).
    ``model`` is the decision model this client binds (``jev-1.16.0``), which
    must be a ``decisions`` model in ``catalog`` (the core's default unless the
    deployment gives its own). ``http`` is the shared ``httpx2`` client; give
    it the CA bundle the deployment needs. ``auth`` sends the caller's token
    to the listener, once it requires one (3.3); never a provider key.
    """

    def __init__(
        self,
        base_url: str,
        http: httpx2.AsyncClient,
        *,
        model: str,
        timeout_seconds: float = GUARD_TIMEOUT_SECONDS,
        catalog: ModelCatalog | None = None,
        auth: httpx2.Auth | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        catalog = catalog if catalog is not None else default_model_catalog()
        self._entry: ModelEntry = catalog.require(model, ModelKind.DECISIONS)
        self._url = f"{base_url.rstrip('/')}/v1/decisions"
        self._http = http
        self._timeout = timeout_seconds
        self._auth = auth

    @property
    def model(self) -> str:
        return self._entry.id

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        if not questions:
            return ()
        names = [q.name for q in questions]
        if len(set(names)) != len(names):
            raise DecisionRequestError("question names repeat in one request")
        annotate_call_span({DecisionAttr.MODEL: self._entry.id})
        body: JsonObject = {
            "model": self._entry.id,
            "input": input.text,
            "questions": [_question(q) for q in questions],
        }
        response, request_id = await self._post(body)
        reply = _read(response, request_id)
        usage = Usage(
            input_tokens=reply.usage.input_tokens, output_tokens=reply.usage.output_tokens
        )
        try:
            answers = _answers(reply.answers, questions)
        except ValueError as exc:
            raise DecisionUnavailableError(
                f"the Decisions reply did not fit the questions: {exc}",
                status=response.status_code,
                request_id=request_id,
            ) from exc
        annotate_call_span(
            {
                DecisionAttr.ANSWERED_BY: reply.model or self._entry.id,
                DecisionAttr.INPUT_TOKENS: usage.input_tokens,
                DecisionAttr.OUTPUT_TOKENS: usage.output_tokens,
                DecisionAttr.COST_USD: str(self._entry.cost_usd(usage)),
                DecisionAttr.REFUSED: [a.question for a in answers if isinstance(a, Refused)],
            }
        )
        return answers

    async def _post(self, body: JsonObject) -> tuple[httpx2.Response, str | None]:
        """The 2xx response and the provider's request id, or a typed failure."""
        try:
            async with asyncio.timeout(self._timeout):
                if self._auth is None:
                    response = await self._http.post(self._url, json=body)
                else:
                    response = await self._http.post(self._url, json=body, auth=self._auth)
        except TimeoutError as exc:
            raise DecisionUnavailableError(
                f"the Decisions call to {self._url} timed out after {self._timeout:g}s"
            ) from exc
        except httpx2.HTTPError as exc:
            raise DecisionUnavailableError(
                f"the Decisions call to {self._url} failed: {exc}"
            ) from exc
        request_id = _request_id(response)
        annotate_call_span(
            {DecisionAttr.HTTP_STATUS: response.status_code}
            | ({DecisionAttr.REQUEST_ID: request_id} if request_id else {})
        )
        if response.status_code // 100 != 2:
            raise _status_error(response, request_id)
        return response, request_id


def _question(question: Question) -> JsonObject:
    wire: JsonObject = {
        "type": question.kind.value,
        "name": question.name,
        "instructions": question.instructions,
    }
    if question.kind is QuestionKind.CHOICE:
        wire["choices"] = list[JsonValue]({"value": o} for o in question.options)
    elif question.kind is QuestionKind.SCORE:
        wire["levels"] = list[JsonValue]({"label": o} for o in question.options)
    return wire


def _request_id(response: httpx2.Response) -> str | None:
    return next((response.headers[h] for h in REQUEST_ID_HEADERS if h in response.headers), None)


def _status_error(response: httpx2.Response, request_id: str | None) -> DecisionError:
    status = response.status_code
    text = _error_text(response)
    if status == 502 and text.strip() == _UNTRANSLATABLE:
        message = "the gateway could not translate the decision model's answer (HTTP 502)"
    else:
        message = f"the Decisions call returned HTTP {status}: {text}"
    error = DecisionRequestError if status in REQUEST_ERROR_STATUSES else DecisionUnavailableError
    return error(message, status=status, request_id=request_id)


def _error_text(response: httpx2.Response) -> str:
    try:
        wire = _WireError.model_validate_json(response.content)
    except ValidationError:
        return response.text[:500]
    if wire.error is not None and wire.error.message:
        return wire.error.message
    if isinstance(wire.detail, _WireError.Detail) and wire.detail.message:
        return wire.detail.message
    if isinstance(wire.detail, str) and wire.detail:
        return wire.detail
    return response.text[:500]


def _read(response: httpx2.Response, request_id: str | None) -> _WireDecision:
    try:
        return _WireDecision.model_validate_json(response.content)
    except ValidationError as exc:
        raise DecisionUnavailableError(
            f"the Decisions reply could not be read: {exc}",
            status=response.status_code,
            request_id=request_id,
        ) from exc


def _answers(wire: Sequence[_WireAnswer], questions: tuple[Question, ...]) -> tuple[Answer, ...]:
    by_name: dict[str, _WireAnswer] = {}
    for answer in wire:
        if answer.name is None:
            raise ValueError("an answer has no name")
        if answer.name in by_name:
            raise ValueError(f"two answers for {answer.name!r}")
        by_name[answer.name] = answer
    asked = {q.name for q in questions}
    unasked = sorted(set(by_name) - asked)
    if unasked:
        raise ValueError(f"answers for questions not asked: {unasked}")
    missing = [q.name for q in questions if q.name not in by_name]
    if missing:
        raise ValueError(f"no answer for {missing}")
    return tuple(_answer(by_name[q.name], q) for q in questions)


def _answer(answer: _WireAnswer, question: Question) -> Answer:
    if isinstance(answer, _RefusalAnswer):
        return Refused(question=question.name, reason="refused by the decision model")
    if question.kind is QuestionKind.PREDICATE:
        if not isinstance(answer, _PredicateAnswer):
            raise ValueError(f"{question.name!r} is a predicate, answered as {answer.type}")
        return Probability(question=question.name, p=answer.probability)
    if question.kind is QuestionKind.CHOICE:
        if not isinstance(answer, _ChoiceAnswer):
            raise ValueError(f"{question.name!r} is a choice, answered as {answer.type}")
        pairs = [(str(p.value), p.probability) for p in answer.probabilities]
    else:
        if not isinstance(answer, _ScoreAnswer):
            raise ValueError(f"{question.name!r} is a score, answered as {answer.type}")
        pairs = [(p.label, p.probability) for p in answer.probabilities]
    reported = dict(pairs)
    if len(reported) != len(pairs):
        raise ValueError(f"{question.name!r} lists an option more than once")
    return Distribution(
        question=question.name, probabilities=_distribution(reported, question.options)
    )


def _distribution(reported: Mapping[str, float], options: tuple[str, ...]) -> dict[str, float]:
    unknown = sorted(set(reported) - set(options))
    if unknown:
        raise ValueError(f"probabilities for options not offered: {unknown}")
    total = sum(reported.values())
    if not math.isclose(total, 1.0, abs_tol=SUM_TOLERANCE):
        raise ValueError(f"the probabilities sum to {total:g}, not 1")
    return {option: reported.get(option, 0.0) / total for option in options}
