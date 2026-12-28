"""The OpenAI Chat Completions wire shapes that mr-governor sends and reads.

This module is the agreed shape of the ``OpenAIChat`` protocol (plan 3.1): the
adapter builds request bodies with these models and reads replies with them,
and a fake provider (the testkit's mock, plan 3.6) can answer in the same
shape. Field names follow OpenAI's Chat Completions reference
(https://developers.openai.com/api/reference/resources/chat) and OpenRouter's
(https://openrouter.ai/docs/api/reference/overview), read 2026-12-27:

- Request: ``model``, ``messages``, ``max_completion_tokens`` (``max_tokens``
  is deprecated at OpenAI and rejected by its reasoning models; OpenRouter
  lists ``max_completion_tokens`` for the models mr-governor prices),
  ``tools`` of ``type: function``, and ``reasoning_effort`` only to turn
  reasoning off for a model the catalog says thinks by default.
- Messages: ``system``; ``user`` with string content; ``assistant`` with
  string-or-null content and ``tool_calls`` (``function.arguments`` is a JSON
  string); ``tool`` with ``tool_call_id`` and string content.
- Reply: ``choices[0].message`` and ``finish_reason`` (``stop``, ``length``,
  ``tool_calls``, ``content_filter``, ``error``), ``model`` and ``usage``
  (``prompt_tokens`` counts every prompt token, cached ones included;
  ``prompt_tokens_details.cached_tokens`` and OpenRouter's
  ``prompt_tokens_details.cache_write_tokens`` split it).

Request models forbid unknown fields (we write them); reply models ignore
them, so a new vendor field never breaks a call.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

__all__ = [
    "ChatAssistantMessage",
    "ChatChoice",
    "ChatCompletion",
    "ChatError",
    "ChatFunction",
    "ChatFunctionCall",
    "ChatMessage",
    "ChatReplyMessage",
    "ChatRequest",
    "ChatSystemMessage",
    "ChatTool",
    "ChatToolCall",
    "ChatToolMessage",
    "ChatUsage",
    "ChatUserMessage",
    "PromptTokensDetails",
]


class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _In(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


# ----- request -------------------------------------------------------------------


class ChatFunction(_Out):
    name: str
    description: str = ""
    parameters: dict[str, JsonValue]


class ChatTool(_Out):
    type: Literal["function"] = "function"
    function: ChatFunction


class ChatFunctionCall(_Out):
    name: str
    arguments: str
    """A JSON object, serialized."""


class ChatToolCall(_Out):
    id: str
    type: Literal["function"] = "function"
    function: ChatFunctionCall


class ChatSystemMessage(_Out):
    role: Literal["system"] = "system"
    content: str


class ChatUserMessage(_Out):
    role: Literal["user"] = "user"
    content: str


class ChatAssistantMessage(_Out):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: tuple[ChatToolCall, ...] | None = None


class ChatToolMessage(_Out):
    role: Literal["tool"] = "tool"
    tool_call_id: str
    content: str


type ChatMessage = ChatSystemMessage | ChatUserMessage | ChatAssistantMessage | ChatToolMessage


class ChatRequest(_Out):
    model: str
    messages: tuple[ChatMessage, ...]
    max_completion_tokens: int = Field(gt=0)
    tools: tuple[ChatTool, ...] | None = None
    reasoning_effort: Literal["none"] | None = None


# ----- reply ---------------------------------------------------------------------


class _ReplyFunctionCall(_In):
    name: str = ""
    arguments: str = ""


class _ReplyToolCall(_In):
    id: str = ""
    type: str = "function"
    function: _ReplyFunctionCall = _ReplyFunctionCall()


class ChatReplyMessage(_In):
    role: str = "assistant"
    content: str | None = None
    tool_calls: list[_ReplyToolCall] | None = None
    refusal: str | None = None


class ChatChoice(_In):
    index: int = 0
    message: ChatReplyMessage = ChatReplyMessage()
    finish_reason: str | None = None


class PromptTokensDetails(_In):
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    """OpenRouter's count of prompt tokens written to the provider's cache."""


class ChatUsage(_In):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_tokens_details: PromptTokensDetails | None = None


class ChatCompletion(_In):
    model: str = Field(min_length=1)
    choices: list[ChatChoice] = Field(min_length=1)
    usage: ChatUsage = ChatUsage()


class ChatError(_In):
    """An error body: ``{"error": {"message": ..., "type"|"code": ...}}`` at OpenAI and OpenRouter."""

    class Detail(_In):
        message: str = ""
        type: str | None = None
        code: JsonValue = None

    error: Detail = Detail()
