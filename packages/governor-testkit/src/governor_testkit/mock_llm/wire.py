"""The two wire protocols the mock speaks: Anthropic Messages and OpenAI Chat Completions.

Each :class:`Wire` reads the part of a request the mock needs (the model and
the tool names offered), checks the protocol's credential header, and writes
a scripted turn, or a scripted error, in the provider's response shape. The
shapes follow the providers' API references for the fields a client reads:

- Anthropic: ``content`` blocks (``text``, ``tool_use`` with ``id``,
  ``name`` and ``input``), ``stop_reason`` and ``usage.input_tokens`` /
  ``usage.output_tokens``; errors as ``{"type": "error", "error": {"type",
  "message"}}``.
- OpenAI: ``choices[0].message`` (``content`` and ``tool_calls`` of type
  ``function`` with ``arguments`` as a JSON string), ``finish_reason`` and
  ``usage.prompt_tokens`` / ``completion_tokens`` / ``total_tokens``; errors
  as ``{"error": {"message", "type", "param", "code"}}``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from governor_core.types.json import JsonObject, JsonValue
from governor_testkit.mock_llm.script import MockProtocol, MockStop, MockTurn

__all__ = [
    "ANTHROPIC",
    "OPENAI",
    "WIRES",
    "MockRequest",
    "ResolvedCall",
    "Wire",
    "resolve_tool",
]

_NOT_WIRE = re.compile(r"[^A-Za-z0-9_-]")


class MockRequest(BaseModel):
    """The part of a request the mock reads, in either protocol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    tools: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ResolvedCall:
    """A scripted call under the wire name the request offered for it."""

    wire_name: str
    arguments: JsonObject


def resolve_tool(name: str, offered: tuple[str, ...]) -> str | None:
    """The offered wire name for the runtime's tool ``name``, or ``None`` if none matches.

    Gateway adapters map ``target/tool`` to a name the provider accepts. The
    mock does not copy any one adapter's map: it accepts the name as it is,
    with ``/`` as ``__`` (``llm-anthropic``'s rule), or with every other
    character outside ``[A-Za-z0-9_-]`` as ``_`` as well, whichever the
    request offered.
    """
    doubled = name.replace("/", "__")
    for candidate in (name, doubled, _NOT_WIRE.sub("_", doubled)):
        if candidate in offered:
            return candidate
    return None


class Wire(Protocol):
    """One wire protocol, as the mock serves it."""

    @property
    def protocol(self) -> MockProtocol: ...

    @property
    def path(self) -> str:
        """The request path, under the provider's base URL."""
        ...

    def read(self, body: bytes) -> MockRequest:
        """The model and offered tools; raises ``pydantic.ValidationError`` if unreadable."""
        ...

    def credentials(self, headers: Mapping[str, str], key: str) -> tuple[bool, bool]:
        """``(had_provider_key, had_caller_token)`` from lower-cased ``headers``."""
        ...

    def completion(
        self, turn: MockTurn, model: str, calls: tuple[ResolvedCall, ...], ids: Callable[[], int]
    ) -> JsonObject: ...

    def error(self, kind: str, message: str) -> JsonObject: ...


def _bearer(headers: Mapping[str, str]) -> str | None:
    value = headers.get("authorization", "")
    scheme, _, token = value.partition(" ")
    return token.strip() if scheme.lower() == "bearer" else None


# ----- Anthropic Messages -------------------------------------------------------------


class _AnthropicTool(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    name: str


class _AnthropicBody(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    model: str = Field(min_length=1)
    tools: tuple[_AnthropicTool, ...] = ()


class _Anthropic:
    protocol = MockProtocol.ANTHROPIC
    path = "/v1/messages"

    def read(self, body: bytes) -> MockRequest:
        parsed = _AnthropicBody.model_validate_json(body)
        return MockRequest(model=parsed.model, tools=tuple(t.name for t in parsed.tools))

    def credentials(self, headers: Mapping[str, str], key: str) -> tuple[bool, bool]:
        return headers.get("x-api-key") == key, "authorization" in headers

    def completion(
        self, turn: MockTurn, model: str, calls: tuple[ResolvedCall, ...], ids: Callable[[], int]
    ) -> JsonObject:
        content: list[JsonValue] = []
        if turn.text:
            content.append({"type": "text", "text": turn.text})
        for call in calls:
            content.append(
                {
                    "type": "tool_use",
                    "id": f"toolu_mock_{ids()}",
                    "name": call.wire_name,
                    "input": dict(call.arguments),
                }
            )
        return {
            "id": f"msg_mock_{ids()}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": turn.stop_reason.value,
            "stop_sequence": None,
            "usage": {"input_tokens": turn.input_tokens, "output_tokens": turn.output_tokens},
        }

    def error(self, kind: str, message: str) -> JsonObject:
        return {"type": "error", "error": {"type": kind, "message": message}}


# ----- OpenAI Chat Completions --------------------------------------------------------


class _OpenAIFunction(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    name: str


class _OpenAITool(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    type: str = "function"
    function: _OpenAIFunction


class _OpenAIBody(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    model: str = Field(min_length=1)
    tools: tuple[_OpenAITool, ...] = ()


_FINISH = {
    MockStop.END_TURN: "stop",
    MockStop.TOOL_USE: "tool_calls",
    MockStop.MAX_TOKENS: "length",
    MockStop.REFUSAL: "content_filter",
}


class _OpenAI:
    protocol = MockProtocol.OPENAI
    path = "/v1/chat/completions"

    def read(self, body: bytes) -> MockRequest:
        parsed = _OpenAIBody.model_validate_json(body)
        names = tuple(t.function.name for t in parsed.tools if t.type == "function")
        return MockRequest(model=parsed.model, tools=names)

    def credentials(self, headers: Mapping[str, str], key: str) -> tuple[bool, bool]:
        # The provider key and a caller's token share one header on this wire:
        # the gateway's key must have replaced whatever the caller sent.
        bearer = _bearer(headers)
        had_key = bearer == key
        return had_key, "authorization" in headers and not had_key

    def completion(
        self, turn: MockTurn, model: str, calls: tuple[ResolvedCall, ...], ids: Callable[[], int]
    ) -> JsonObject:
        message: JsonObject = {"role": "assistant", "content": turn.text or None}
        if calls:
            message["tool_calls"] = [
                {
                    "id": f"call_mock_{ids()}",
                    "type": "function",
                    "function": {
                        "name": call.wire_name,
                        "arguments": json.dumps(dict(call.arguments)),
                    },
                }
                for call in calls
            ]
        return {
            "id": f"chatcmpl-mock-{ids()}",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {"index": 0, "message": message, "finish_reason": _FINISH[turn.stop_reason]}
            ],
            "usage": {
                "prompt_tokens": turn.input_tokens,
                "completion_tokens": turn.output_tokens,
                "total_tokens": turn.input_tokens + turn.output_tokens,
            },
        }

    def error(self, kind: str, message: str) -> JsonObject:
        return {"error": {"message": message, "type": kind, "param": None, "code": None}}


ANTHROPIC: Wire = _Anthropic()
OPENAI: Wire = _OpenAI()
WIRES: tuple[Wire, ...] = (ANTHROPIC, OPENAI)
