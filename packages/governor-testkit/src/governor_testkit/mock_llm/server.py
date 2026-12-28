"""The mock provider's apps: the provider side (both wire protocols) and the control side."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import threading
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import uvicorn
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from governor_testkit.gateway.http import serve_asgi
from governor_testkit.mock_llm.script import (
    CallRecord,
    MockProtocol,
    MockScript,
    MockState,
    MockTurn,
)
from governor_testkit.mock_llm.wire import WIRES, MockRequest, ResolvedCall, Wire, resolve_tool
from governor_testkit.scripted_llm import ScriptError

__all__ = [
    "MockLlm",
    "MockLlmSettings",
    "control_app",
    "main",
    "provider_app",
    "serve_provider",
]

_log = logging.getLogger(__name__)


@dataclass
class MockLlm:
    """The script and the call log, shared by the provider app and the control app.

    ``api_key`` is the provider key the gateway must attach on Anthropic's
    wire, and ``openai_api_key`` on OpenAI's (the same key unless set). Both
    are dummies: the mock never sees a real key.
    """

    api_key: str
    openai_api_key: str | None = None
    turns: list[MockTurn] = field(default_factory=list)
    calls: list[CallRecord] = field(default_factory=list)
    _ids: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def key_for(self, protocol: MockProtocol) -> str:
        if protocol is MockProtocol.OPENAI and self.openai_api_key is not None:
            return self.openai_api_key
        return self.api_key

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

    @property
    def remaining(self) -> int:
        """Turns not yet answered (as ``ScriptedModelClient.remaining``)."""
        return self.state().remaining

    def assert_exhausted(self) -> None:
        """Every turn was answered (as ``ScriptedModelClient.assert_exhausted``)."""
        left = self.remaining
        if left:
            raise ScriptError(f"the mock provider has {left} scripted turn(s) left")

    def answer(self, wire: Wire, headers: dict[str, str], body: bytes) -> Response:
        """Answer one call on ``wire``. ``headers`` are lower-cased."""
        had_key, had_token = wire.credentials(headers, self.key_for(wire.protocol))
        try:
            request = wire.read(body)
        except ValidationError as exc:
            return self._error(wire, 400, "invalid_request_error", f"unreadable request: {exc}")
        with self._lock:
            response = self._answer(wire, request, had_key, had_token)
            self.calls.append(
                CallRecord(
                    protocol=wire.protocol,
                    model=request.model,
                    tools=request.tools,
                    had_provider_key=had_key,
                    had_caller_token=had_token,
                    status=response.status_code,
                )
            )
        return response

    def _next_id(self) -> int:
        return next(self._ids)

    @staticmethod
    def _error(wire: Wire, status: int, kind: str, message: str) -> JSONResponse:
        return JSONResponse(wire.error(kind, message), status_code=status)

    def _answer(self, wire: Wire, request: MockRequest, had_key: bool, had_token: bool) -> Response:
        if not had_key:
            return self._error(wire, 401, "authentication_error", "invalid provider key")
        if had_token:
            return self._error(
                wire, 400, "invalid_request_error", "a caller's token reached the provider"
            )
        if not self.turns:
            return self._error(wire, 400, "invalid_request_error", "the mock script is exhausted")
        turn = self.turns[0]
        if turn.error is not None:
            self.turns.pop(0)
            return self._error(wire, turn.error.status, turn.error.kind, turn.error.message)
        calls: list[ResolvedCall] = []
        for call in turn.calls:
            wire_name = resolve_tool(call.name, request.tools)
            if wire_name is None and call.unoffered:
                wire_name = call.name
            if wire_name is None:
                return self._error(
                    wire,
                    400,
                    "invalid_request_error",
                    f"the script calls {call.name}, but the request offered only "
                    f"{sorted(request.tools)}",
                )
            calls.append(ResolvedCall(wire_name=wire_name, arguments=call.arguments))
        self.turns.pop(0)
        return JSONResponse(wire.completion(turn, request.model, tuple(calls), self._next_id))


def provider_app(
    mock: MockLlm, *, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
) -> Starlette:
    """The provider side: each wire's ``POST`` route, and ``GET /healthz``.

    A turn's ``delay_seconds`` is waited out with ``sleep`` before it is answered.
    """

    def route(wire: Wire) -> Route:
        async def endpoint(request: Request) -> Response:
            headers = {k.lower(): v for k, v in request.headers.items()}
            body = await request.body()
            delay = mock.next_delay()
            if delay:
                await sleep(delay)
            return mock.answer(wire, headers, body)

        return Route(wire.path, endpoint, methods=["POST"])

    async def healthz(request: Request) -> Response:
        return PlainTextResponse("ok\n")

    async def unknown(request: Request) -> Response:
        # Logged, so a gateway that rewrites a call onto a path the mock does
        # not serve shows up in the container's log, not only as a 502.
        _log.warning("no such provider route: %s %s", request.method, request.url.path)
        return JSONResponse({"error": {"message": "no such route"}}, status_code=404)

    return Starlette(
        routes=[
            *(route(wire) for wire in WIRES),
            Route("/healthz", healthz, methods=["GET"]),
            Route("/{path:path}", unknown, methods=["GET", "POST", "PUT", "DELETE"]),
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


@contextmanager
def serve_provider(mock: MockLlm) -> Iterator[str]:
    """Serve the provider side on an ephemeral localhost port (plain HTTP); yields its base URL.

    For tests that point a real gateway adapter at the mock in process, with
    no container: load the script with :meth:`MockLlm.load`.
    """
    with serve_asgi(provider_app(mock), name="mock provider") as url:
        yield url


class MockLlmSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MRG_MOCK_LLM_", extra="forbid", frozen=True)

    api_key: str = Field(min_length=1)
    """The provider key the gateway must attach (a dummy: never a real key)."""
    openai_api_key: str | None = Field(default=None, min_length=1)
    """The key for OpenAI's wire, if the gateway holds a different one there."""
    host: str = "0.0.0.0"  # a container listens on all interfaces
    port: int = Field(default=8443, ge=1, le=65535)
    control_port: int = Field(default=8080, ge=1, le=65535)
    tls_cert_file: str = Field(min_length=1)
    tls_key_file: str = Field(min_length=1)


async def _serve(settings: MockLlmSettings) -> None:
    mock = MockLlm(api_key=settings.api_key, openai_api_key=settings.openai_api_key)
    provider = uvicorn.Server(
        uvicorn.Config(
            provider_app(mock),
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
    _log.info("mock provider on %s (HTTPS), control on %s", settings.port, settings.control_port)
    await asyncio.gather(provider.serve(), control.serve())


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_serve(MockLlmSettings()))  # fields come from the environment
