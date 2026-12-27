"""The ``Guard`` port: allow, redact or block one piece of content (architecture 7.6).

Guards run in guard-service, memory-service and the engine, never as a
control in the worker. They fail closed. A ``GuardChain`` (Phase 6) orders
guards from cheap to expensive; the first ``block`` wins.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from governor_core.fail_mode import FailMode
from governor_core.registry import Port

__all__ = [
    "GUARD_PORT",
    "Allow",
    "Block",
    "Guard",
    "GuardInput",
    "GuardPoint",
    "Redact",
    "StubGuard",
    "Verdict",
]


class GuardPoint(StrEnum):
    """The guard points of architecture 7.6."""

    INBOUND_CONTEXT = "g1"
    LLM_REQUEST = "g2"
    LLM_RESPONSE = "g3"
    TOOL_AUTHORIZATION = "g4"
    MEMORY_WRITE = "g5"
    FINAL_OUTPUT = "g6"
    TOOL_SUPPLY_CHAIN = "g7"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GuardInput(_Frozen):
    point: GuardPoint
    content: str
    sub: str | None = None
    """The token subject the content belongs to, where there is one."""
    metadata: Mapping[str, str] = Field(default_factory=dict)


class Allow(_Frozen):
    kind: Literal["allow"] = "allow"


class Redact(_Frozen):
    kind: Literal["redact"] = "redact"
    content: str


class Block(_Frozen):
    kind: Literal["block"] = "block"
    reason: str = Field(min_length=1)


type Verdict = Annotated[Allow | Redact | Block, Field(discriminator="kind")]


@runtime_checkable
class Guard(Protocol):
    async def check(self, input: GuardInput) -> Verdict: ...


class StubGuard:
    """Returns one fixed verdict. There is deliberately no default: an
    allow-everything guard would be an "off" mode."""

    def __init__(self, verdict: Verdict) -> None:
        self._verdict = verdict
        self.checked: list[GuardInput] = []

    async def check(self, input: GuardInput) -> Verdict:
        self.checked.append(input)
        return self._verdict


GUARD_PORT = Port[Guard](name="guard", fail_mode=FailMode.CLOSED)
