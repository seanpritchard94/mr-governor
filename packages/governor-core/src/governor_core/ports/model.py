"""The ``ModelClient`` port: one completion in mr-governor's canonical format.

The request and response types belong to this port (review queue, 0.3 item 9).
An adapter pairs the client with a wire protocol and an endpoint (the Bridge
of architecture 7.4) and translates to and from its vendor's types. It meters
the call's cost inline, from the model catalog, and returns it on the
response (CLAUDE.md, Security and Audit). It does not retry: LLM retries
belong to the gateway.

Tool names in ``tools`` and in the response's tool calls are mr-governor's
qualified names (``target/tool``). A provider that does not accept ``/`` in a
tool name is the adapter's problem: it maps names on the way out and back.

A model call carries its caller's credential (plan 3.3): the LLM listener
requires the visit's phase token, as the MCP listener does. A client that
can carry one is a :class:`CallerBoundModelClient`; the worker binds it to
each visit's :class:`CallerAuth`, which renews the token as it ages. The
credential is the caller's, never a provider key.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from governor_core.fail_mode import FailMode
from governor_core.registry import Port
from governor_core.types.cost import Cost, Usage
from governor_core.types.messages import Message, Role, Section
from governor_core.types.tools import ToolSpec

__all__ = [
    "MODEL_PORT",
    "CallerAuth",
    "CallerBoundModelClient",
    "ModelClient",
    "ModelError",
    "ModelRequestRefused",
    "ModelRequest",
    "ModelResponse",
    "StopReason",
    "StubModelClient",
]


class StopReason(StrEnum):
    """Why the model stopped. Adapters map vendor reasons onto this closed set."""

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    OTHER = "other"


class ModelRequest(BaseModel):
    """One completion request.

    ``model`` is a model id, already bound from the phase's tier by the run's
    configuration (architecture 7.4). ``prompt_cache`` asks the adapter to send
    cache markers if the catalog says the model supports them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    system: tuple[Section, ...] = ()
    messages: tuple[Message, ...] = Field(min_length=1)
    tools: tuple[ToolSpec, ...] = ()
    max_tokens: PositiveInt
    prompt_cache: bool = True


class ModelResponse(BaseModel):
    """One completion: the assistant message, why it stopped, and what it cost."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: Message
    stop_reason: StopReason
    model: str = Field(min_length=1)
    """The model id that answered, as the gateway reports it."""
    usage: Usage = Usage()
    cost: Cost = Cost()

    @model_validator(mode="after")
    def _assistant(self) -> Self:
        if self.message.role is not Role.ASSISTANT:
            raise ValueError("a model response must be an assistant message")
        return self


class ModelError(Exception):
    """A completion failed. Adapters raise this (or a subclass), never a vendor error."""


class ModelRequestRefused(ModelError):
    """The gateway or provider refused this request for its own sake: its content,
    its credentials, its caller's limits, or a model the adapter cannot price.

    It says nothing about the dependency's health, so a circuit breaker does not
    count it as a failure (plan 3.5). Adapters raise it for HTTP 4xx replies
    other than 408, and raise plain :class:`ModelError` for 5xx replies, 408,
    transport failures and unreadable replies.
    """


@runtime_checkable
class ModelClient(Protocol):
    """Makes one completion. Implementations must be safe to call concurrently."""

    async def complete(self, request: ModelRequest) -> ModelResponse: ...


@runtime_checkable
class CallerAuth(Protocol):
    """The caller's credential for the next model call."""

    async def authorization(self) -> str:
        """The ``Authorization`` header value to send (``Bearer <token>``).

        Raises :class:`ModelRequestRefused` when there is none to send.
        """
        ...


@runtime_checkable
class CallerBoundModelClient(ModelClient, Protocol):
    """A ``ModelClient`` that can send each call with a caller's credential."""

    def for_caller(self, caller: CallerAuth) -> ModelClient:
        """This client, sending every call with ``caller``'s credential."""
        ...


class StubModelClient:
    """Returns scripted responses in order, then raises :class:`ModelError`.

    The testkit's scripted LLM (plan 0.6) supersedes this for tests that need
    more; this stub exists so the port has an implementation in the core.
    """

    def __init__(self, responses: Iterable[ModelResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if not self._responses:
            raise ModelError("StubModelClient has no scripted responses left")
        return self._responses.pop(0)


MODEL_PORT = Port[ModelClient](name="model", fail_mode=FailMode.CLOSED)
"""No null object: a run with no model cannot do anything useful."""
