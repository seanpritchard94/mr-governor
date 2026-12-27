"""A scripted LLM: a ``ModelClient`` that returns canned completions in the canonical format.

Ported tests and the parity suite (plan 1.8) drive a real runtime with it
instead of GOVERNOR's private ``_ScriptedLLM`` stubs. A script is a sequence
of steps, consumed one per ``complete`` call:

- a :class:`Turn` (text, tool calls, or both), built with :func:`say`,
  :func:`call` or :func:`finish`;
- a ready :class:`~governor_core.ports.model.ModelResponse`;
- a function of the request that returns either, for a step that depends on
  what the runtime sent.

The client checks the script against what a model could actually do: by
default a scripted tool call must name a tool the request offered, as a
model sees only the tools it is given, so a script that calls a tool the
gateway never listed fails loudly instead of passing for the wrong reason.

When the script runs out the client raises
:class:`~governor_core.ports.model.ModelError`, as a failing model call
would, and :meth:`ScriptedModelClient.assert_exhausted` checks afterwards
that every step was used.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from governor_core.ports.model import ModelError, ModelRequest, ModelResponse, StopReason
from governor_core.types.cost import Cost, Usage
from governor_core.types.json import JsonObject
from governor_core.types.messages import Block, Message, Role, Section, Source, ToolUseBlock
from governor_core.types.tools import ToolCall

__all__ = [
    "FINISH_TOOL",
    "ScriptError",
    "ScriptStep",
    "ScriptedModelClient",
    "ScriptedToolCall",
    "Turn",
    "call",
    "finish",
    "say",
]

FINISH_TOOL = "signal_transition"
"""The finish tool's default name (architecture 7.7). The runtime owns its schema."""


NO_USAGE = Usage()
NO_COST = Cost()


class ScriptError(AssertionError):
    """The script does not fit the conversation: a test bug, not a model failure."""


@dataclass(frozen=True, slots=True)
class ScriptedToolCall:
    name: str
    arguments: JsonObject = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Turn:
    """One assistant turn: optional text, then tool calls in order."""

    text: str = ""
    calls: tuple[ScriptedToolCall, ...] = ()
    usage: Usage = Usage()
    cost: Cost = Cost()
    stop_reason: StopReason | None = None
    """``None`` derives it: ``tool_use`` if the turn calls tools, else ``end_turn``."""

    def __post_init__(self) -> None:
        if not self.text and not self.calls:
            raise ScriptError("a scripted turn needs text or at least one tool call")


type ScriptStep = Turn | ModelResponse | Callable[[ModelRequest], Turn | ModelResponse]


def say(text: str, *, usage: Usage = NO_USAGE, cost: Cost = NO_COST) -> Turn:
    """A turn with text only."""
    return Turn(text=text, usage=usage, cost=cost)


def call(
    name: str,
    arguments: JsonObject | None = None,
    *more: tuple[str, JsonObject],
    text: str = "",
    usage: Usage = NO_USAGE,
    cost: Cost = NO_COST,
) -> Turn:
    """A turn that calls ``name`` (a qualified ``target/tool``), then any ``more`` calls."""
    calls = (ScriptedToolCall(name, arguments or {}),) + tuple(
        ScriptedToolCall(n, a) for n, a in more
    )
    return Turn(text=text, calls=calls, usage=usage, cost=cost)


def finish(
    trigger: str,
    *,
    tool: str = FINISH_TOOL,
    text: str = "",
    arguments: JsonObject | None = None,
    usage: Usage = NO_USAGE,
    cost: Cost = NO_COST,
) -> Turn:
    """A turn that calls the finish tool with ``trigger`` and any other ``arguments``.

    The argument names beyond ``trigger`` are the runtime's finish-tool
    schema (``PhaseSpec.finish_tool``), so pass them as the runtime expects.
    """
    payload: JsonObject = {**(arguments or {}), "trigger": trigger}
    return Turn(text=text, calls=(ScriptedToolCall(tool, payload),), usage=usage, cost=cost)


class ScriptedModelClient:
    """Answers each ``complete`` call with the next step of its script.

    ``strict_tools`` (default ``True``) refuses a scripted call to a tool the
    request did not offer. Turn it off to script a model that names a tool it
    was not given, for example to test how a runtime handles that.

    Safe to call concurrently: each call takes the next step atomically.
    """

    def __init__(
        self,
        script: Iterable[ScriptStep],
        *,
        strict_tools: bool = True,
        model: str | None = None,
    ) -> None:
        self._steps = list(script)
        self._strict_tools = strict_tools
        self._model = model
        self._ids = itertools.count(1)
        self.requests: list[ModelRequest] = []
        self.responses: list[ModelResponse] = []

    @property
    def remaining(self) -> int:
        return len(self._steps)

    def extend(self, steps: Iterable[ScriptStep]) -> None:
        self._steps.extend(steps)

    def assert_exhausted(self) -> None:
        if self._steps:
            raise ScriptError(f"{len(self._steps)} scripted step(s) were never used")

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if not self._steps:
            raise ModelError(f"the script has no step for request {len(self.requests)}")
        step = self._steps.pop(0)
        produced = step(request) if callable(step) else step
        response = (
            produced if isinstance(produced, ModelResponse) else self._render(produced, request)
        )
        self._check_tools(response, request)
        self.responses.append(response)
        return response

    def _render(self, turn: Turn, request: ModelRequest) -> ModelResponse:
        blocks: list[Block] = []
        if turn.text:
            blocks.append(Section(text=turn.text, source=Source.MODEL))
        for scripted in turn.calls:
            blocks.append(
                ToolUseBlock(
                    call=ToolCall(
                        id=f"call-{next(self._ids)}",
                        name=scripted.name,
                        arguments=scripted.arguments,
                    )
                )
            )
        stop = turn.stop_reason or (StopReason.TOOL_USE if turn.calls else StopReason.END_TURN)
        return ModelResponse(
            message=Message(role=Role.ASSISTANT, content=tuple(blocks)),
            stop_reason=stop,
            model=self._model or request.model,
            usage=turn.usage,
            cost=turn.cost,
        )

    def _check_tools(self, response: ModelResponse, request: ModelRequest) -> None:
        if not self._strict_tools:
            return
        offered = {spec.name for spec in request.tools}
        unknown = [c.name for c in response.message.tool_calls if c.name not in offered]
        if unknown:
            raise ScriptError(
                f"request {len(self.requests)}: the script calls {unknown}, "
                f"but the request offered only {sorted(offered)}"
            )
