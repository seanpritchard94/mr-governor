"""The base class for immutable value types."""

from pydantic import BaseModel, ConfigDict

__all__ = ["FrozenModel"]


class FrozenModel(BaseModel):
    """A frozen model that rejects unknown fields (CLAUDE.md, Type Safety)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
