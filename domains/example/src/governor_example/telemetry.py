"""The research domain's run-span attributes, mapped from its ``domain_outcome`` (plan 1.6, 8.3).

Scores, counts and flags only: the answer's text stays in the outcome, out
of span attributes. Observability fails open: a field of the wrong shape is
left out, never raised on.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from governor_core.types.json import JsonObject, JsonValue

__all__ = ["ExampleOutcomeTelemetry"]

PREFIX = "governor.example."
_NUMBERS = ("score", "coverage", "precision", "best_visit_score", "target_score")
_COUNTS = ("evidence_count", "uncovered")
_FLAGS = ("reached_target", "has_answer")


def _number(value: JsonValue) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _count(value: JsonValue) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class ExampleOutcomeTelemetry:
    def run_span_attributes(self, domain_outcome: JsonObject) -> Mapping[str, JsonValue]:
        attributes: dict[str, JsonValue] = {}
        for key in _NUMBERS:
            number = _number(domain_outcome.get(key))
            if number is not None:
                attributes[PREFIX + key] = number
        for key in _COUNTS:
            count = _count(domain_outcome.get(key))
            if count is not None:
                attributes[PREFIX + key] = count
        sources = domain_outcome.get("fetched_sources")
        if isinstance(sources, list):
            attributes[PREFIX + "fetched_sources"] = len(sources)
        for key in _FLAGS:
            flag = domain_outcome.get(key)
            if isinstance(flag, bool):
                attributes[PREFIX + key] = flag
        return attributes
