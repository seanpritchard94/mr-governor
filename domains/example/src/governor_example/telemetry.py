"""The example domain's run-span attributes, mapped from its ``domain_outcome`` (plan 1.6).

Observability fails open: a field of the wrong shape is left out, never raised on.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from governor_core.types.json import JsonObject, JsonValue

__all__ = ["ExampleOutcomeTelemetry"]

PREFIX = "governor.example."


def _number(value: JsonValue) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


class ExampleOutcomeTelemetry:
    def run_span_attributes(self, domain_outcome: JsonObject) -> Mapping[str, JsonValue]:
        attributes: dict[str, JsonValue] = {}
        for key in ("score", "best_visit_score", "target_score"):
            number = _number(domain_outcome.get(key))
            if number is not None:
                attributes[PREFIX + key] = number
        notes = domain_outcome.get("notes")
        if isinstance(notes, int) and not isinstance(notes, bool):
            attributes[PREFIX + "notes"] = notes
        for key in ("reached_target", "has_draft"):
            flag = domain_outcome.get(key)
            if isinstance(flag, bool):
                attributes[PREFIX + key] = flag
        return attributes
