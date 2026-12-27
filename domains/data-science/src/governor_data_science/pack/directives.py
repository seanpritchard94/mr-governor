"""The resample rule and the engine's synthetic directives (plan 1.3, architecture 7.7).

**The resample rule** is GOVERNOR's ``_augment_directive_for_l1_refusal``
(with ``_synthetic_backtrack_directive``). When ``stack_models`` refused
during a visit because the training split came from ``resample`` (refusal
code :data:`~governor_data_science.pack.results.REFUSAL_STACK_ON_RESAMPLED`,
GOVERNOR's ``reject_stack_if_resampled``), and the visit ends in a backtrack,
``resample`` is added to the directive's forbidden tools and removed from its
required ones, merging into the agent's own directive or making one. The
refusing tool is ``stack_models``, not ``resample`` (open finding 11).
GOVERNOR detected the refusal by a substring of the message; here it is the
structured code on the visit's tool-call events.

It runs from ``on_phase_end`` on every exit path (the agent's signal, a gate,
a spent budget), so GOVERNOR's separate copies for each forced exit collapse
into one.
"""

from __future__ import annotations

from collections.abc import Iterable

from governor_core.events import ToolCalled
from governor_core.types.directives import BacktrackDirective
from governor_data_science.pack.results import REFUSAL_STACK_ON_RESAMPLED, refusal_code
from governor_data_science.pack.tools import Tool

__all__ = [
    "RESAMPLE_BAN_NOTE",
    "RESAMPLE_STRIP_NOTE",
    "apply_resample_rule",
    "saw_resample_refusal",
]

RESAMPLE_BAN_NOTE = (
    "Engine-augmented: an L1 OOF-leak refusal fired on stack_models this phase. "
    "Auto-added 'resample' to forbidden_tools so the re-entered phase keeps the split "
    "unresampled; stack_models is otherwise structurally blocked. Use "
    "class_weight='balanced' or scale_pos_weight on the base estimators instead."
)
RESAMPLE_STRIP_NOTE = (
    " The agent's required_tools also listed 'resample'; stripped it because the ban is "
    "authoritative. To clear cached resample state, call any dataset-mutating FE tool "
    "(e.g. create_formula_column, add_lag_features, drop_columns); "
    "load_or_split_train_test detects the column drift and clears the resample flag "
    "automatically."
)


def saw_resample_refusal(events: Iterable[ToolCalled]) -> bool:
    """Whether ``stack_models`` refused on a resampled split during the visit."""
    return any(
        event.tool == str(Tool.STACK_MODELS)
        and refusal_code(event.structured_content) == REFUSAL_STACK_ON_RESAMPLED
        for event in events
    )


def apply_resample_rule(
    directive: BacktrackDirective | None, events: Iterable[ToolCalled]
) -> BacktrackDirective | None:
    """The directive with the resample ban added, if the visit saw the refusal.

    Returns ``directive`` unchanged when there was no refusal or the ban is
    already in place with nothing to strip. The caller applies it only to a
    backtrack exit, never to ``success``.
    """
    if not saw_resample_refusal(events):
        return directive
    base = directive or BacktrackDirective()
    resample = Tool.RESAMPLE
    add_ban = resample not in base.forbidden_tools
    strip = resample in base.required_tools
    if not add_ban and not strip:
        return base
    note = RESAMPLE_BAN_NOTE + (RESAMPLE_STRIP_NOTE if strip else "")
    return base.model_copy(
        update={
            "required_tools": base.required_tools - {resample},
            "forbidden_tools": base.forbidden_tools | {resample},
            "rationale": f"{base.rationale}\n\n{note}" if base.rationale else note,
        }
    )
