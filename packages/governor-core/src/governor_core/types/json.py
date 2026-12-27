"""JSON value types shared by the canonical types."""

from pydantic import JsonValue

__all__ = ["JsonObject", "JsonValue"]

type JsonObject = dict[str, JsonValue]
"""A JSON object, such as tool arguments or structured tool content."""
