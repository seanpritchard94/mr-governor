"""mr-governor's canonical message format.

A conversation is a system prompt (a sequence of :class:`Section`) and a
sequence of :class:`Message`. Every piece of text is a :class:`Section` that
carries its :class:`Source`, so prompt assembly can present untrusted content
(a README, tool results, recalled memory, anything a model wrote) as data
rather than as instructions (:func:`render_section`).

**Guards never rely on these labels.** The agent worker writes them, and the
worker is not a security boundary (architecture principle 1). The guard
service screens everything except the instruction sections the engine
registered for the visit, wherever they appear, and treats every other label
as a hint at most (architecture section 7.6, "Provenance"). A label here can
make prompt assembly safer; it can never make content trusted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from governor_core.types.tools import ToolCall, ToolResult

__all__ = [
    "Block",
    "Message",
    "Role",
    "Section",
    "Source",
    "ToolResultBlock",
    "ToolUseBlock",
    "render_section",
    "render_sections",
]


class Source(StrEnum):
    """Where a section's text came from."""

    INSTRUCTION = "instruction"
    """Written by the engine from trusted inputs: the domain's prompts, goal
    and metric lines, the fixed frame of a backtrack directive."""

    GATE = "gate"
    """A message a phase gate injected (a reminder, a scorecard), in the
    gate's own words. It renders unframed, like an instruction, so a gate
    must never interpolate tool output, model text or memory into it: put
    quoted content in its own section with that content's source, so the
    data frame applies (``render_sections``)."""

    README = "readme"
    """Documentation supplied with the run's inputs."""

    TOOL_RESULT = "tool_result"
    """Text a tool returned."""

    MEMORY = "memory"
    """An item recalled from memory."""

    MODEL = "model"
    """Text a model wrote: an assistant turn, or a directive's hypothesis and
    rationale carried into a later prompt."""

    @property
    def presents_as_data(self) -> bool:
        """Whether prompt assembly frames this text as data, not instructions."""
        return self not in (Source.INSTRUCTION, Source.GATE)


class Role(StrEnum):
    """Who a message is from. The system prompt is not a message."""

    USER = "user"
    ASSISTANT = "assistant"


class Section(BaseModel):
    """A piece of text with its source.

    ``key`` optionally names the section (``"goal"``, ``"readme"``), so the
    engine can register instruction sections and context providers can be
    traced. It is a label, like ``source``, and carries no trust.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["text"] = "text"
    text: str
    source: Source
    key: str | None = Field(default=None, min_length=1)


class ToolUseBlock(BaseModel):
    """An assistant's request to call a tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["tool_use"] = "tool_use"
    call: ToolCall


class ToolResultBlock(BaseModel):
    """A tool's answer to one :class:`ToolUseBlock`, matched by call id."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["tool_result"] = "tool_result"
    call_id: str = Field(min_length=1)
    result: ToolResult

    @property
    def source(self) -> Source:
        return Source.TOOL_RESULT


type Block = Annotated[Section | ToolUseBlock | ToolResultBlock, Field(discriminator="type")]


class Message(BaseModel):
    """One turn of a conversation.

    Assistant turns hold model text and tool calls. User turns hold
    sections from any non-model-turn source (and model text quoted from an
    earlier turn, such as a directive's rationale) and tool results.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Role
    content: tuple[Block, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _blocks_fit_role(self) -> Message:
        for block in self.content:
            if self.role is Role.ASSISTANT:
                if isinstance(block, ToolResultBlock):
                    raise ValueError("an assistant message cannot hold a tool result")
                if isinstance(block, Section) and block.source is not Source.MODEL:
                    raise ValueError(
                        f"assistant text must have source {Source.MODEL.value!r}, "
                        f"not {block.source.value!r}"
                    )
            elif isinstance(block, ToolUseBlock):
                raise ValueError("a user message cannot hold a tool call")
        return self

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(b.call for b in self.content if isinstance(b, ToolUseBlock))


_DATA_OPEN = '<data source="{source}">'
_DATA_CLOSE = "</data>"
_CLOSING_TAG = re.compile(r"</(data)", re.IGNORECASE)


def render_section(section: Section) -> str:
    """Render a section's text for a prompt.

    Instruction and gate text is returned as is. Any other source is framed
    as data, so the model can tell it apart from instructions::

        <data source="tool_result">
        ...
        </data>

    A closing tag inside the text (in any case) is escaped, so the text cannot end the
    frame early. This is presentation only, not a control: the guard service
    screens the content whatever the frame says.
    """
    if not section.source.presents_as_data:
        return section.text
    body = _CLOSING_TAG.sub(r"<\\/\1", section.text)
    return f"{_DATA_OPEN.format(source=section.source.value)}\n{body}\n{_DATA_CLOSE}"


def render_sections(sections: Iterable[Section], *, separator: str = "\n\n") -> str:
    """Render several sections in order, each framed by its own source.

    Use this to assemble text that mixes instructions with quoted data (a
    gate's scorecard that cites a tool result), rather than formatting the
    data into the instruction text.
    """
    return separator.join(render_section(section) for section in sections)
