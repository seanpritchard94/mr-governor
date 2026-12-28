"""A mock of Anthropic's Messages API, for the compose stack (plan 1.7).

The compose stack runs no real model in Phase 1 (live runs start in 2.6), so
agentgateway's LLM listener forwards to this server instead of the
provider. It answers ``POST /v1/messages`` with the next step of a script, in
the provider's wire format, so the agent-worker's ``llm-anthropic`` adapter,
the gateway and the reference runtime all run for real.

- **The provider key.** Every Messages call must carry ``x-api-key`` equal to
  the key the mock was started with: the gateway attaches it, the worker never
  holds it. A call without it gets 401, as the provider would answer. A call
  that still carries a bearer token is refused too (the gateway must not
  forward the worker's credentials). The mock records whether each call had
  the key, so a test can show who held it.
- **The script** is a list of turns, consumed one per call across the whole
  stack (Phase 1 runs one run at a time). A turn has text, tool calls, or
  both. A call names its tool as the runtime does (``notes/add_note``, or the
  finish tool ``signal_transition``); the mock sends it under the wire name
  the request offered for it (``notes__add_note``), and refuses with 400 a
  call to a tool the request did not offer, as a model sees only the tools it
  is given. A call past the end of the script also gets 400. A turn may hold
  its answer back for ``delay_seconds``, which keeps a run in flight while a
  compose test looks at it (the network checks of plan 2.5).
- **Control** (``PUT /_mock/script``, ``GET /_mock/state``) is for the
  compose-layer tests, from the host's loopback only.

Run it with ``python -m governor_testkit.mock_anthropic``: it serves HTTPS on
``MRG_MOCK_LLM_PORT`` (8443) with ``MRG_MOCK_LLM_TLS_CERT_FILE`` and
``MRG_MOCK_LLM_TLS_KEY_FILE``, plus a plain-HTTP control port
(``MRG_MOCK_LLM_CONTROL_PORT``, 8080) that compose publishes on the host's
loopback, so the test driver needs no certificate.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import uvicorn
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from governor_core.types.json import JsonObject, JsonValue

__all__ = [
    "MockCall",
    "MockLlm",
    "MockLlmSettings",
    "MockScript",
    "MockState",
    "MockTurn",
    "control_app",
    "main",
    "messages_app",
    "wire_name",
]

_log = logging.getLogger(__name__)


def wire_name(name: str) -> str:
    """The name ``llm-anthropic`` sends for tool ``name`` (``target/tool`` becomes ``target__tool``)."""
    return name.replace("/", "__")


class MockCall(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    """The tool as the runtime names it: ``target/tool``, or the finish tool."""
    arguments: JsonObject = Field(default_factory=dict)


class MockTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = ""
    calls: tuple[MockCall, ...] = ()
    input_tokens: int = Field(default=100, ge=0)
    output_tokens: int = Field(default=20, ge=0)
    delay_seconds: float = Field(default=0.0, ge=0.0, le=300.0)
    """How long the mock waits before it answers with this turn."""


class MockScript(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    turns: tuple[MockTurn, ...]


class CallRecord(BaseModel):
    """What the mock saw of one Messages call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    tools: tuple[str, ...]
    had_api_key: bool
    had_bearer: bool
    status: int


class MockState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    remaining: int
    calls: tuple[CallRecord, ...]


class _Request(BaseModel):
    """The part of a Messages request the mock reads."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    class Tool(BaseModel):
        model_config = ConfigDict(extra="ignore", frozen=True)
        name: str

    model: str = Field(min_length=1)
    tools: tuple[Tool, ...] = ()


def _error(status: int, kind: str, message: str) -> JSONResponse:
    return JSONResponse(
        {"type": "error", "error": {"type": kind, "message": message}}, status_code=status
    )


@dataclass
class MockLlm:
    """The script and the call log, shared by the Messages app and the control app."""

    api_key: str
    turns: list[MockTurn] = field(default_factory=list)
    calls: list[CallRecord] = field(default_factory=list)
    _ids: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def load(self, script: MockScript) -> None:
        with self._lock:
            self.turns = list(script.turns)
            self.calls = []

    def state(self) -> MockState:
        with self._lock:
            return MockState(remaining=len(self.turns), calls=tuple(self.calls))

    def next_delay(self) -> float:
        """The delay of the turn the next call gets (0 when the script is exhausted)."""
        with self._lock:
            return self.turns[0].delay_seconds if self.turns else 0.0

    def answer(self, headers: dict[str, str], body: bytes) -> Response:
        had_key = headers.get("x-api-key") == self.api_key
        had_bearer = headers.get("authorization", "").lower().startswith("bearer ")
        try:
            request = _Request.model_validate_json(body)
        except ValidationError as exc:
            return _error(400, "invalid_request_error", f"unreadable request: {exc}")
        offered = tuple(tool.name for tool in request.tools)
        with self._lock:
            response = self._answer(request, offered, had_key, had_bearer)
            self.calls.append(
                CallRecord(
                    model=request.model,
                    tools=offered,
                    had_api_key=had_key,
                    had_bearer=had_bearer,
                    status=response.status_code,
                )
            )
        return response

    def _answer(
        self, request: _Request, offered: tuple[str, ...], had_key: bool, had_bearer: bool
    ) -> Response:
        if not had_key:
            return _error(401, "authentication_error", "invalid x-api-key")
        if had_bearer:
            return _error(400, "invalid_request_error", "a bearer token reached the provider")
        if not self.turns:
            return _error(400, "invalid_request_error", "the mock script is exhausted")
        turn = self.turns[0]
        content: list[JsonValue] = []
        if turn.text:
            content.append({"type": "text", "text": turn.text})
        for call in turn.calls:
            wire = wire_name(call.name)
            if wire not in offered:
                return _error(
                    400,
                    "invalid_request_error",
                    f"the script calls {call.name} ({wire}), but the request offered "
                    f"only {sorted(offered)}",
                )
            content.append(
                {
                    "type": "tool_use",
                    "id": f"toolu_mock_{next(self._ids)}",
                    "name": wire,
                    "input": dict(call.arguments),
                }
            )
        self.turns.pop(0)
        body: JsonObject = {
            "id": f"msg_mock_{next(self._ids)}",
            "type": "message",
            "role": "assistant",
            "model": request.model,
            "content": content,
            "stop_reason": "tool_use" if turn.calls else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": turn.input_tokens, "output_tokens": turn.output_tokens},
        }
        return JSONResponse(body)


def messages_app(
    mock: MockLlm, *, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
) -> Starlette:
    """The provider side: ``POST /v1/messages`` and ``GET /healthz``."""

    async def messages(request: Request) -> Response:
        headers = {k.lower(): v for k, v in request.headers.items()}
        body = await request.body()
        delay = mock.next_delay()
        if delay:
            await sleep(delay)
        return mock.answer(headers, body)

    async def healthz(request: Request) -> Response:
        return PlainTextResponse("ok\n")

    return Starlette(
        routes=[
            Route("/v1/messages", messages, methods=["POST"]),
            Route("/healthz", healthz, methods=["GET"]),
        ]
    )


def control_app(mock: MockLlm) -> Starlette:
    """The test driver's side: load a script, read the state."""

    async def put_script(request: Request) -> Response:
        try:
            script = MockScript.model_validate_json(await request.body())
        except ValidationError as exc:
            return JSONResponse(
                {"error": json.loads(exc.json(include_url=False, include_input=False))},
                status_code=422,
            )
        mock.load(script)
        return Response(mock.state().model_dump_json(), media_type="application/json")

    async def get_state(request: Request) -> Response:
        return Response(mock.state().model_dump_json(), media_type="application/json")

    async def healthz(request: Request) -> Response:
        return PlainTextResponse("ok\n")

    return Starlette(
        routes=[
            Route("/_mock/script", put_script, methods=["PUT"]),
            Route("/_mock/state", get_state, methods=["GET"]),
            Route("/healthz", healthz, methods=["GET"]),
        ]
    )


class MockLlmSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MRG_MOCK_LLM_", extra="forbid", frozen=True)

    api_key: str = Field(min_length=1)
    """The provider key the gateway must attach (a dummy: never a real key)."""
    host: str = "0.0.0.0"  # a container listens on all interfaces
    port: int = Field(default=8443, ge=1, le=65535)
    control_port: int = Field(default=8080, ge=1, le=65535)
    tls_cert_file: str = Field(min_length=1)
    tls_key_file: str = Field(min_length=1)


async def _serve(settings: MockLlmSettings) -> None:
    mock = MockLlm(api_key=settings.api_key)
    provider = uvicorn.Server(
        uvicorn.Config(
            messages_app(mock),
            host=settings.host,
            port=settings.port,
            ssl_certfile=settings.tls_cert_file,
            ssl_keyfile=settings.tls_key_file,
            log_level="warning",
        )
    )
    control = uvicorn.Server(
        uvicorn.Config(
            control_app(mock), host=settings.host, port=settings.control_port, log_level="warning"
        )
    )
    await asyncio.gather(provider.serve(), control.serve())


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_serve(MockLlmSettings()))  # fields come from the environment


if __name__ == "__main__":
    main()
