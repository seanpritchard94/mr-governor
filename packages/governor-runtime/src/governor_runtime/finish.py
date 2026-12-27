"""The finish tool, ``signal_transition`` (architecture 7.7).

Ported from GOVERNOR's ``SignalTransitionParams``. The model calls it to end
the visit with a trigger, its reasoning, and (for a backtrack) a directive
that binds the phase it re-enters. The runtime serves it itself: it never
reaches the gateway.

:func:`finish_tool_spec` builds the schema the engine sends in
``PhaseSpec.finish_tool``, with the phase's triggers as an enum. The runtime
parses a call with :class:`SignalTransition` whatever schema the spec
carried, so a malformed call is rejected back to the model, not trusted.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from governor_core.gates import FINISH_TOOL
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolSpec

__all__ = ["SignalTransition", "finish_tool_spec"]


class SignalTransition(BaseModel):
    """The finish tool's arguments. Model-generated, so unknown fields are refused."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trigger: str
    reasoning: str = ""
    directive: BacktrackDirective | None = None


_DESCRIPTION = (
    "Signal that the current phase is complete and a transition should occur. "
    "Use a trigger that this phase declares."
)


def finish_tool_spec(triggers: Sequence[str], *, name: str = FINISH_TOOL) -> ToolSpec:
    """The finish tool's schema for a phase with these ``triggers``."""
    schema: JsonObject = SignalTransition.model_json_schema()
    properties = schema.get("properties")
    if isinstance(properties, dict):
        properties["trigger"] = {"type": "string", "enum": list(triggers)}
    return ToolSpec(name=name, description=_DESCRIPTION, input_schema=schema)
