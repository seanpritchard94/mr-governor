"""Schema helpers for tool parameters and tool results.

- :class:`ToolParams` is the base for a tool's parameter model: unknown
  arguments are refused (CLAUDE.md, model-generated tool arguments).
- :data:`JsonDict`, :data:`JsonListDict` and :func:`coerce_json_object`
  come from GOVERNOR's ``tools/schemas.py`` (``OptionalParams`` and its
  helper): a model sometimes sends a dict argument as a JSON string of the
  dict, so these fields parse such a string before validating it.
- :class:`ToolOutput` is what a tool returns, and :class:`ToolFailure` what
  it raises for an expected failure. The kit renders both the same way for
  inline calls and finished jobs (:func:`render`), with the message in the
  text and in the structured content, so a runtime that shows the model
  structured content (Pydantic AI) and one that shows text (the reference
  runtime) show it the same thing (review queue, spikes S3 and S5, item 2).
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from governor_core.types.json import JsonObject, JsonValue
from governor_core.types.tools import REFUSAL_CODE_KEY
from governor_mcp_kit.protocol import ErrorCode, JobResult

__all__ = [
    "JsonDict",
    "JsonListDict",
    "ToolFailure",
    "ToolOutput",
    "ToolParams",
    "coerce_json_object",
    "render",
]


class ToolParams(BaseModel):
    """Base for a tool's parameter model. Unknown arguments fail loudly."""

    model_config = ConfigDict(extra="forbid")


# Any: a validator sees the raw argument, whatever the model sent.
def coerce_json_object(value: Any) -> Any:
    """Parse a JSON string into its value; pass anything else, or unparsable text, through.

    A string that does not parse is left as it is, so the field's own
    validator still fails with its usual message.
    """
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


JsonDict = Annotated[dict[str, object] | None, BeforeValidator(coerce_json_object)]
"""An optional dict argument that also accepts a JSON string of the dict."""

JsonListDict = Annotated[dict[str, list[object]] | None, BeforeValidator(coerce_json_object)]
"""An optional dict-of-lists argument (a parameter grid) that also accepts a JSON string."""


class ToolOutput(BaseModel):
    """What a tool returns: a message for the model, and fields for gates.

    ``data`` holds the fields gates read (a shape, a refusal code). It may
    not use the key ``message``, which the kit fills from ``message``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: str
    data: JsonObject = Field(default_factory=dict)
    is_error: bool = False

    @model_validator(mode="after")
    def _message_key_is_reserved(self) -> Self:
        if "message" in self.data:
            raise ValueError("ToolOutput.data may not hold 'message'; set ToolOutput.message")
        return self

    @classmethod
    def error(cls, message: str, code: str, **data: JsonValue) -> ToolOutput:
        """An error result with ``code`` as its ``refusal_code`` (the core's key, which gates and
        ``ToolCalled`` events read)."""
        return cls(message=message, data={REFUSAL_CODE_KEY: code, **data}, is_error=True)

    def structured(self) -> JsonObject:
        return {"message": self.message, **self.data}


class ToolFailure(Exception):
    """An expected failure: the tool refuses or cannot proceed. Becomes an error result."""

    def __init__(
        self, message: str, *, code: str = ErrorCode.TOOL_ERROR, **data: JsonValue
    ) -> None:
        self.message = message
        self.code = code
        self.data = data
        super().__init__(message)

    def output(self) -> ToolOutput:
        return ToolOutput.error(self.message, self.code, **self.data)


def render(output: ToolOutput) -> JobResult:
    """The wire form of a tool's output: text, structured content and the error flag."""
    return JobResult(
        text=output.message, structured_content=output.structured(), is_error=output.is_error
    )
