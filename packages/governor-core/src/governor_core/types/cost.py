"""Token usage and cost of model calls.

Cost is metered inline, in the code path that makes the call, from the model
catalog's prices (CLAUDE.md, Security and Audit). These types only carry the
numbers; the budget of record is what the gateway meters.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

__all__ = ["Cost", "Usage"]


class Usage(BaseModel):
    """Token counts for one call, or summed over many.

    The four counts are disjoint: ``input_tokens`` excludes the tokens
    written to or read from a prompt cache.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    cache_write_tokens: NonNegativeInt = 0
    cache_read_tokens: NonNegativeInt = 0

    @property
    def total_input_tokens(self) -> int:
        """Every input token, cached or not."""
        return self.input_tokens + self.cache_write_tokens + self.cache_read_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
        )


class Cost(BaseModel):
    """Money spent and the usage behind it.

    ``usd`` is a :class:`~decimal.Decimal`, so sums over a run are exact. It
    serializes to JSON as a string.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    usd: Decimal = Field(default=Decimal(0), ge=0, allow_inf_nan=False)
    usage: Usage = Usage()

    @classmethod
    def zero(cls) -> Self:
        return cls()

    def __add__(self, other: Cost) -> Cost:
        return Cost(usd=self.usd + other.usd, usage=self.usage + other.usage)
