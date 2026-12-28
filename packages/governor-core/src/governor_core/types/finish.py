"""The arguments of the finish tool, ``signal_transition`` (architecture 7.7).

Ported from GOVERNOR's ``SignalTransitionParams``. Every agent runtime
parses a finish call with :class:`SignalTransition`, whatever schema the
spec carried, so a malformed call is rejected back to the model, not
trusted. It lives in the core so the reference runtime and third-party
runtime adapters (plan 7.1), which may import only the core, parse it the
same way.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from governor_core.types.directives import BacktrackDirective

__all__ = ["SignalTransition"]


class SignalTransition(BaseModel):
    """The finish tool's arguments. Model-generated, so unknown fields are refused."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trigger: str
    reasoning: str = ""
    directive: BacktrackDirective | None = None
