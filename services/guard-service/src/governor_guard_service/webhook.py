"""agentgateway's guardrail webhook (G1, G2, G3) and the engine's provenance API.

The contract is decision record 0002's (agentgateway v1.8.1,
``crates/agentgateway/src/llm/policy/webhook.rs``):

- ``POST /request`` gets ``{"body": {"messages": [{"role", "content"}]}}``
  before the model; ``POST /response`` gets
  ``{"body": {"choices": [{"message": {"role", "content"}}]}}`` after it.
- The answer is ``{"action": ...}``: pass ``{"reason"?}``, mask
  ``{"body": ..., "reason"?}`` or reject ``{"body": "<text>", "status_code", "reason"?}``.

**This service never masks.** In v1.8.1 a mask rebuilds the provider request
from the webhook's plain role and text pairs (``set_messages``), which drops
tool calls, tool results and cache marks, so an enforced redaction rejects
instead (decision record 0033). The MCP guardrail hook, which sees structured
tool arguments and results, does redact.

The visit's ``sub`` comes from the ``x-mrg-sub`` header, which the gateway
sets from the verified token (``jwt.sub``); an expression that fails removes
the header, so a worker cannot supply its own. Every other header is ignored,
and none is logged (the gateway forwards the client's headers).

``PUT /v1/provenance`` and ``POST /v1/provenance/release`` are the engine's
(``governor_core.engine.provenance``). ``POST /v1/screen`` screens content
at G5 (memory-service) and G6 (the engine's output guard) and answers with
the verdict each item's chain acted on, redactions included
(``governor_core.guard_screen``, plan 6.5). Only the engine, the gateway and
memory-service share a network with this service (plan 2.5), so the worker
cannot reach any of them.

Any failure inside a handler rejects (fail closed).
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from governor_core.guard_screen import SCREEN_PATH, ScreenRequest, ScreenResponse
from governor_core.ports.guard import GuardPoint
from governor_guard_service.ledger import AssistantLedger
from governor_guard_service.provenance import ProvenanceStore, untrusted_fragments
from governor_guard_service.screening import Item, ItemResult, Screener

__all__ = ["SUB_HEADER", "GuardService", "build_app"]

_log = logging.getLogger(__name__)

SUB_HEADER = "x-mrg-sub"
"""Set by the gateway from ``jwt.sub`` (decision record 0002)."""

BLOCK_STATUS = 403
FAILURE_STATUS = 503


# ----- the webhook's wire models (vendor shapes: unknown fields ignored) ------


class _Vendor(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class WebhookMessage(_Vendor):
    role: str
    # Empty when a turn has no text part (an answer that only calls tools).
    content: str = ""


class PromptMessages(_Vendor):
    # Required and non-empty: a shape this service does not know must not pass
    # as "nothing to screen" (fail closed).
    messages: tuple[WebhookMessage, ...] = Field(min_length=1)


class PromptRequest(_Vendor):
    body: PromptMessages


class ResponseChoice(_Vendor):
    message: WebhookMessage


class ResponseChoices(_Vendor):
    choices: tuple[ResponseChoice, ...] = Field(min_length=1)


class ResponseRequest(_Vendor):
    body: ResponseChoices


class PassAction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    reason: str | None = None


class RejectAction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    body: str
    status_code: int
    reason: str | None = None


class WebhookAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: PassAction | RejectAction


# ----- the engine's provenance API (our own: unknown fields forbidden) --------


class ProvenanceRegistration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sub: str = Field(min_length=1, max_length=512)
    sections: tuple[str, ...] = Field(max_length=256)
    expires_at: AwareDatetime | None = None


class ProvenanceRelease(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sub: str = Field(min_length=1, max_length=512)


class ProvenanceAck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sub: str
    registered: int
    status: Literal["registered", "released"]


# ----- the service ----------------------------------------------------------


class GuardService:
    """The webhook's logic, apart from HTTP. Dependencies arrive through the constructor."""

    def __init__(
        self,
        screener: Screener,
        provenance: ProvenanceStore,
        ledger: AssistantLedger,
        *,
        clock: Callable[[], datetime],
    ) -> None:
        self._screener = screener
        self._provenance = provenance
        self._ledger = ledger
        self._clock = clock

    async def check_request(self, request: PromptRequest, sub: str | None) -> WebhookAnswer:
        """G1 for every untrusted fragment, then G2 for every fragment, of every turn.

        Registered sections are cut out of every turn but the assistant's. An assistant turn whose
        text G3 let through for this ``sub`` skips G1 (it was screened when it
        was generated) but not G2.
        """
        if not any(m.content.strip() for m in request.body.messages):
            # Every request has some text; none at all means a shape we cannot read.
            return _failure("the request has no text to screen")
        sections = self._provenance.sections(sub)
        items: list[Item] = []
        for message in request.body.messages:
            assistant = message.role == "assistant"
            screened = assistant and self._ledger.screened(sub, message.content)
            # The engine's sections are never cut from an assistant turn: text
            # the model or worker wrote around one is screened whole.
            trusted = () if assistant else sections
            for fragment in untrusted_fragments(message.content, trusted):
                if not screened:
                    items.append(Item(GuardPoint.INBOUND_CONTEXT, fragment.text))
                items.append(Item(GuardPoint.LLM_REQUEST, fragment.text))
        results = await self._screener.screen(
            items, sub=sub, deadline=self._screener.deadline(), hook="webhook.request"
        )
        return _answer(results)

    async def check_response(self, request: ResponseRequest, sub: str | None) -> WebhookAnswer:
        """G3 for every choice; a choice let through is recorded for the next request's G1."""
        items = [Item(GuardPoint.LLM_RESPONSE, c.message.content) for c in request.body.choices]
        results = await self._screener.screen(
            items, sub=sub, deadline=self._screener.deadline(), hook="webhook.response"
        )
        answer = _answer(results)
        if sub is not None and isinstance(answer.action, PassAction):
            for choice in request.body.choices:
                self._ledger.record(sub, choice.message.content)
        return answer

    async def screen(self, request: ScreenRequest) -> ScreenResponse:
        """G5 or G6: each item through its point's chain; the verdicts acted on, in order.

        Unlike the webhook, this answers a redaction as one: the caller holds
        the content and writes the redacted text itself.
        """
        items = [Item(request.point, content) for content in request.items]
        results = await self._screener.screen(
            items, sub=request.sub, deadline=self._screener.deadline()
        )
        return ScreenResponse(verdicts=tuple(result.verdict for result in results))

    def register(self, registration: ProvenanceRegistration) -> ProvenanceAck:
        ttl = (
            (registration.expires_at - self._clock()).total_seconds()
            if registration.expires_at is not None
            else None
        )
        kept = self._provenance.register(registration.sub, registration.sections, ttl)
        return ProvenanceAck(sub=registration.sub, registered=kept, status="registered")

    def release(self, release: ProvenanceRelease) -> ProvenanceAck:
        self._provenance.release(release.sub)
        self._ledger.release(release.sub)
        return ProvenanceAck(sub=release.sub, registered=0, status="released")


def _answer(results: list[ItemResult]) -> WebhookAnswer:
    for result in results:
        point = result.item.point.value
        if result.blocked:
            return _reject(point, f"{point}: {getattr(result.verdict, 'reason', '')}")
        if result.redacted is not None:
            # A mask would drop the conversation's tool blocks (module docstring).
            return _reject(point, f"{point}: content needs redaction")
    return WebhookAnswer(action=PassAction(reason="clean" if results else "nothing to screen"))


def _reject(point: str, reason: str, status: int = BLOCK_STATUS) -> WebhookAnswer:
    return WebhookAnswer(
        action=RejectAction(
            body=f"blocked by guard-service ({point})", status_code=status, reason=reason
        )
    )


def _failure(reason: str) -> WebhookAnswer:
    return _reject("guard-service", reason, FAILURE_STATUS)


def _json(model: BaseModel, status: int = 200) -> Response:
    return JSONResponse(model.model_dump(mode="json", exclude_none=True), status_code=status)


def build_app(service: GuardService) -> Starlette:
    """The HTTPS app: the webhook, the provenance and screening APIs, and ``GET /healthz``."""

    def webhook[M: BaseModel](
        model: type[M], check: Callable[[M, str | None], Awaitable[WebhookAnswer]]
    ) -> Callable[[Request], Awaitable[Response]]:
        async def handle(request: Request) -> Response:
            # Fail closed: whatever goes wrong, the gateway is told to reject.
            try:
                parsed = model.model_validate_json(await request.body())
            except ValidationError:
                return _json(_failure("the webhook body did not parse"))
            try:
                answer = await check(parsed, request.headers.get(SUB_HEADER) or None)
            except Exception:
                _log.exception("screening failed")
                return _json(_failure("screening failed"))
            return _json(answer)

        return handle

    async def register(request: Request) -> Response:
        try:
            registration = ProvenanceRegistration.model_validate_json(await request.body())
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors(include_input=False)}, status_code=422)
        return _json(service.register(registration))

    async def release(request: Request) -> Response:
        try:
            body = ProvenanceRelease.model_validate_json(await request.body())
        except ValidationError as exc:
            return JSONResponse({"error": exc.errors(include_input=False)}, status_code=422)
        return _json(service.release(body))

    async def screen(request: Request) -> Response:
        try:
            body = ScreenRequest.model_validate_json(await request.body())
        except ValidationError as exc:
            # No input (it may be the content) and no context (not JSON).
            errors = exc.errors(include_input=False, include_context=False)
            return JSONResponse({"error": errors}, status_code=422)
        try:
            answer = await service.screen(body)
        except Exception:
            # Fail closed: the caller gets no verdict and refuses the content.
            _log.exception("screening failed")
            return JSONResponse({"error": "screening failed"}, status_code=FAILURE_STATUS)
        return _json(answer)

    async def healthz(request: Request) -> Response:
        return PlainTextResponse("ok\n")

    return Starlette(
        routes=[
            Route("/request", webhook(PromptRequest, service.check_request), methods=["POST"]),
            Route("/response", webhook(ResponseRequest, service.check_response), methods=["POST"]),
            Route("/v1/provenance", register, methods=["PUT"]),
            Route("/v1/provenance/release", release, methods=["POST"]),
            Route(SCREEN_PATH, screen, methods=["POST"]),
            Route("/healthz", healthz, methods=["GET"]),
        ]
    )
