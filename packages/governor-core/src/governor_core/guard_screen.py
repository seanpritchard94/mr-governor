"""guard-service's screening API for G5 and G6 (architecture 7.6, plan 6.5).

memory-service (G5, after its own Presidio redaction) and the engine (G6,
the domain's output guard) ask guard-service for a verdict on content they
hold, over HTTPS: ``POST /v1/screen`` with a :class:`ScreenRequest`, answered
with a :class:`ScreenResponse` holding one verdict per item, in order. Each
verdict is the one the point's chain acted on, so a shadow link never blocks
or redacts here.

Only :data:`SCREENED_POINTS` are served. G1 to G4 belong to the gateway's
webhook and MCP hook, which screen with the visit's provenance; a caller of
this API has none. These models are shared by guard-service and its client
adapter, so the two sides cannot drift.
"""

from __future__ import annotations

from typing import Final

from pydantic import Field, field_validator

from governor_core.ports.guard import GuardPoint, Verdict
from governor_core.types.base import FrozenModel

__all__ = [
    "MAX_SCREEN_ITEMS",
    "SCREENED_POINTS",
    "SCREEN_PATH",
    "ScreenRequest",
    "ScreenResponse",
]

SCREEN_PATH: Final = "/v1/screen"

SCREENED_POINTS: Final = frozenset({GuardPoint.MEMORY_WRITE, GuardPoint.FINAL_OUTPUT})
"""G5 (memory-service) and G6 (the engine)."""

MAX_SCREEN_ITEMS: Final = 64


class ScreenRequest(FrozenModel):
    """Items to screen at one guard point, for one token subject."""

    point: GuardPoint
    sub: str | None = Field(default=None, min_length=1, max_length=512)
    """The caller's token subject (a run's engine, ``<run_id>/engine``); it labels the log."""
    items: tuple[str, ...] = Field(min_length=1, max_length=MAX_SCREEN_ITEMS)

    @field_validator("point")
    @classmethod
    def _screened_here(cls, point: GuardPoint) -> GuardPoint:
        if point not in SCREENED_POINTS:
            raise ValueError(
                f"{point.value} is screened by the gateway's hooks, not this API "
                f"(only {', '.join(sorted(p.value for p in SCREENED_POINTS))})"
            )
        return point


class ScreenResponse(FrozenModel):
    """One verdict per requested item, in the request's order."""

    verdicts: tuple[Verdict, ...] = Field(min_length=1, max_length=MAX_SCREEN_ITEMS)
