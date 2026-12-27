"""Qualified tool names (`target/tool`).

The policy model names a tool by its MCP target and its tool name, the form
roles, the lifecycle and the gateway's CEL rules use (architecture 7.2). This
is deliberately independent of the name a multiplexing gateway shows on the
wire: agentgateway shows `<target>_<tool>` (decision record 0001), and only
its adapter maps between the two.

Spike S1 found that agentgateway accepts only lowercase letters, digits, `-`
and `.` in target names, and reserves `_`. Restricting targets here keeps
every qualified name compilable, and makes the wire name unambiguous: it
splits at its first `_`.

Plan 0.3 also defines canonical tool types. Until the two are reconciled,
this module is the policy model's own minimal definition.
"""

import re
from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator, model_serializer, model_validator

TARGET_PATTERN = re.compile(r"[a-z0-9.-]+")
"""Target names agentgateway accepts (decision record 0001)."""

TOOL_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,128}")
"""Tool names the MCP specification recommends (1 to 128 of these characters)."""


class QualifiedTool(BaseModel):
    """A tool named by its target, `target/tool`. Parses from and dumps to that string."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target: str
    tool: str

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, value: object) -> object:
        if isinstance(value, str):
            target, sep, tool = value.partition("/")
            if not sep:
                msg = f"tool {value!r} is not qualified: expected 'target/tool'"
                raise ValueError(msg)
            return {"target": target, "tool": tool}
        return value

    @field_validator("target")
    @classmethod
    def _check_target(cls, value: str) -> str:
        if not TARGET_PATTERN.fullmatch(value):
            msg = f"target {value!r} may hold only lowercase letters, digits, '-' and '.'"
            raise ValueError(msg)
        return value

    @field_validator("tool")
    @classmethod
    def _check_tool(cls, value: str) -> str:
        if not TOOL_PATTERN.fullmatch(value):
            msg = f"tool name {value!r} must be 1 to 128 letters, digits, '_', '-' or '.'"
            raise ValueError(msg)
        return value

    @model_serializer
    def _to_string(self) -> str:
        return str(self)

    @classmethod
    def parse(cls, text: str) -> Self:
        """Parse `target/tool`, raising `pydantic.ValidationError` if it is malformed."""
        return cls.model_validate(text)

    def __str__(self) -> str:
        return f"{self.target}/{self.tool}"
