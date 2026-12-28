"""Tool specs, tool calls and tool results, independent of any MCP SDK."""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field, field_validator

from governor_core.types.json import JsonObject

__all__ = ["REFUSAL_CODE_KEY", "TOOL_NAME_PATTERN", "ToolCall", "ToolResult", "ToolSpec"]

TOOL_NAME_PATTERN = r"^[A-Za-z0-9_./-]{1,128}$"
"""Tool names as MCP allows them, plus ``/`` for qualified ``target/tool`` names."""

REFUSAL_CODE_KEY = "refusal_code"
"""The structured-content key under which a tool reports why it refused.

A tool that declines to act (such as ``stack_models`` refusing a resampled
split) returns a short code under this key, so gates and engine policy match
on the code, never on message text (architecture 7.8, review queue 1.5).
"""


def _empty_object_schema() -> JsonObject:
    return {"type": "object"}


class ToolSpec(BaseModel):
    """A tool as listed to the model: its name, description and JSON Schemas."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=TOOL_NAME_PATTERN)
    description: str = ""
    input_schema: JsonObject = Field(default_factory=_empty_object_schema)
    output_schema: JsonObject | None = None

    @field_validator("input_schema", "output_schema")
    @classmethod
    def _object_schema(cls, schema: JsonObject | None) -> JsonObject | None:
        # MCP requires a tool's input (and any output) schema to describe an
        # object, because arguments and structured content are objects.
        if schema is not None and schema.get("type") != "object":
            raise ValueError('a tool schema must have "type": "object"')
        return schema


class ToolCall(BaseModel):
    """One tool call a model asked for. ``arguments`` are model-generated."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    name: str = Field(pattern=TOOL_NAME_PATTERN)
    arguments: JsonObject = Field(default_factory=dict)


class ToolResult(BaseModel):
    """What a tool returned: text for the model, and optional structured content.

    Gates read ``structured_content`` (such as a shape or a refusal code),
    never ``text`` (architecture section 7.8).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = ""
    structured_content: JsonObject | None = None
    is_error: bool = False

    @property
    def model_text(self) -> str:
        """What a model is shown: the text, or the structured content as sorted JSON if there is none."""
        if not self.text and self.structured_content is not None:
            return json.dumps(self.structured_content, sort_keys=True)
        return self.text

    @property
    def refusal_code(self) -> str | None:
        """The tool's refusal code (:data:`REFUSAL_CODE_KEY`), if it reported one."""
        content = self.structured_content
        code = content.get(REFUSAL_CODE_KEY) if content is not None else None
        return code if isinstance(code, str) and code else None
