"""The mock provider's script and state: what it will answer, and what it saw.

Protocol-neutral: a turn says what the model "does" (text, tool calls, a
stop reason or an error), and :mod:`governor_testkit.mock_llm.wire` writes
it in the shape of the protocol the call arrived on.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from governor_core.ports.model import StopReason
from governor_core.types.json import JsonObject
from governor_testkit.scripted_llm import ScriptError, ScriptStep, Turn

__all__ = [
    "CallRecord",
    "MockCall",
    "MockError",
    "MockProtocol",
    "MockScript",
    "MockState",
    "MockStop",
    "MockTurn",
    "mock_turns",
]


class MockProtocol(StrEnum):
    """The wire protocols the mock serves (architecture section 7.4's two)."""

    ANTHROPIC = "anthropic-messages"
    """Anthropic's Messages API, ``POST /v1/messages``."""
    OPENAI = "openai-chat"
    """OpenAI's Chat Completions API, ``POST /v1/chat/completions``."""


class MockStop(StrEnum):
    """Why a turn ends, when the script says so; otherwise it follows from the turn."""

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"


class MockCall(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    """The tool as the runtime names it: ``target/tool``, or the finish tool."""
    arguments: JsonObject = Field(default_factory=dict)
    unoffered: bool = False
    """Call it although the request did not offer it, under the runtime's name as it is.

    A model that names a tool it was not given, as a confused or a hostile one
    can: the client is not a security boundary, so the gateway must refuse the
    call (plan 2.3). Without it, a call the request did not offer fails the
    request with a 400, which catches a script that drifted from the tools.
    """


class MockError(BaseModel):
    """A provider failure, answered in place of a completion (for fault tests)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: int = Field(ge=400, le=599)
    kind: str = Field(default="api_error", min_length=1)
    """The provider's error type, such as ``overloaded_error`` or ``rate_limit_error``."""
    message: str = "scripted provider error"


class MockTurn(BaseModel):
    """One model call's answer. ``error`` excludes text, calls and a stop reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = ""
    calls: tuple[MockCall, ...] = ()
    stop: MockStop | None = None
    """Defaults to ``tool_use`` when the turn calls a tool, else ``end_turn``."""
    error: MockError | None = None
    input_tokens: int = Field(default=100, ge=0)
    output_tokens: int = Field(default=20, ge=0)
    delay_seconds: float = Field(default=0.0, ge=0.0, le=300.0)
    """How long the mock waits before it answers with this turn (keeps a run in
    flight while a compose test looks at it: the network checks of plan 2.5)."""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.error is not None and (self.text or self.calls or self.stop is not None):
            raise ValueError("an error turn has no text, calls or stop reason")
        if self.stop is MockStop.TOOL_USE and not self.calls:
            raise ValueError("stop 'tool_use' needs at least one call")
        return self

    @property
    def stop_reason(self) -> MockStop:
        if self.stop is not None:
            return self.stop
        return MockStop.TOOL_USE if self.calls else MockStop.END_TURN


class MockScript(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    turns: tuple[MockTurn, ...]


class CallRecord(BaseModel):
    """What the mock saw of one model call.

    ``had_provider_key`` is whether the call carried the provider key in the
    protocol's own header (``x-api-key`` for Anthropic, ``Authorization:
    Bearer`` for OpenAI). ``had_caller_token`` is whether it also carried any
    other credential: a bearer token on Anthropic's wire, or a bearer that is
    not the provider key on OpenAI's. The gateway attaches the first and must
    strip the worker's phase token, so a passing call has the first and not
    the second.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol: MockProtocol
    model: str
    tools: tuple[str, ...]
    had_provider_key: bool
    had_caller_token: bool
    status: int


class MockState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    remaining: int
    calls: tuple[CallRecord, ...]


def mock_turns(steps: Iterable[ScriptStep]) -> tuple[MockTurn, ...]:
    """A :mod:`~governor_testkit.scripted_llm` script as the mock's turns.

    So a test written for :class:`~governor_testkit.scripted_llm.ScriptedModelClient`
    can run the same conversation through a real gateway adapter and the mock.
    Only :class:`~governor_testkit.scripted_llm.Turn` steps translate: a ready
    response or a function of the request has no wire form, and raises
    :class:`~governor_testkit.scripted_llm.ScriptError`. Usage carries over
    when the turn sets it; otherwise the mock's defaults apply.
    """
    turns: list[MockTurn] = []
    for step in steps:
        if not isinstance(step, Turn):
            raise ScriptError(f"only scripted turns run on the mock provider, not {step!r}")
        stop = None
        if step.stop_reason is not None:
            if step.stop_reason is StopReason.OTHER:
                raise ScriptError("the mock provider has no wire form for stop reason 'other'")
            stop = MockStop(step.stop_reason.value)
        usage = (
            {"input_tokens": step.usage.input_tokens, "output_tokens": step.usage.output_tokens}
            if step.usage.input_tokens or step.usage.output_tokens
            else {}
        )
        turns.append(
            MockTurn.model_validate(
                {
                    "text": step.text,
                    "calls": [{"name": c.name, "arguments": c.arguments} for c in step.calls],
                    "stop": stop,
                    **usage,
                }
            )
        )
    return tuple(turns)
