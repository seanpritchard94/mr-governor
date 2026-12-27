"""The engine's part of a visit's prompt, and the finish tool's schema.

The engine writes the fixed frames from trusted inputs (:attr:`Source.INSTRUCTION`)
and quotes everything a model wrote (a directive's hypothesis and rationale,
an earlier visit's summary) as :attr:`Source.MODEL`, so prompt assembly
presents it as data (review queue, 0.3 item 8). Tool names in a frame are
validated qualified names.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from governor_core.engine_policy import VisitRecord
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject
from governor_core.types.messages import Section, Source
from governor_core.types.tools import ToolSpec

__all__ = [
    "FINISH_TOOL",
    "MAX_ATTEMPTS_IN_PROMPT",
    "OpenFinding",
    "attempt_sections",
    "directive_sections",
    "finding_sections",
    "finish_tool_spec",
]

FINISH_TOOL = "signal_transition"
MAX_ATTEMPTS_IN_PROMPT = 5
"""As GOVERNOR's ``_MAX_ATTEMPTS_IN_PROMPT``."""


@dataclass(frozen=True, slots=True)
class OpenFinding:
    """A forward directive not yet discharged: some of its required tools are uncalled."""

    directive: BacktrackDirective
    origin_phase: str
    origin_index: int


def _tools(tools: frozenset[object]) -> str:
    return ", ".join(sorted(str(t) for t in tools))


def _quoted(text: str, key: str) -> tuple[Section, ...]:
    return (Section(text=text, source=Source.MODEL, key=key),) if text.strip() else ()


def directive_sections(directive: BacktrackDirective) -> tuple[Section, ...]:
    """The directive the re-entered phase must honour."""
    lines = ["You re-entered this phase after a backtrack. The directive binds this visit."]
    if directive.required_tools:
        lines.append(
            f"Call each of these before you signal success: {_tools(directive.required_tools)}."
        )
    if directive.forbidden_tools:
        lines.append(f"Do not call: {_tools(directive.forbidden_tools)}.")
    lines.append("The hypothesis and rationale below were written by the previous phase.")
    return (
        Section(text="\n".join(lines), source=Source.INSTRUCTION, key="directive"),
        *_quoted(directive.hypothesis, "directive.hypothesis"),
        *_quoted(directive.rationale, "directive.rationale"),
    )


def finding_sections(findings: Sequence[OpenFinding]) -> tuple[Section, ...]:
    """Open findings from earlier phases: advisory, not binding."""
    sections: list[Section] = []
    for finding in findings:
        sections.append(
            Section(
                text=(
                    f"Open finding from {finding.origin_phase}: it asked for "
                    f"{_tools(finding.directive.required_tools)}. Advisory, not binding."
                ),
                source=Source.INSTRUCTION,
                key="open_finding",
            )
        )
        sections.extend(_quoted(finding.directive.hypothesis, "open_finding.hypothesis"))
    return tuple(sections)


def attempt_sections(phase: str, attempts: Sequence[VisitRecord]) -> tuple[Section, ...]:
    """Earlier attempts at this phase that were backtracked or demoted."""
    relevant = [a for a in attempts if a.phase == phase][-MAX_ATTEMPTS_IN_PROMPT:]
    if not relevant:
        return ()
    sections = [
        Section(
            text=(
                f"Prior attempts for {phase}. These are context, not prohibitions: "
                "reuse what was working and change only what was not."
            ),
            source=Source.INSTRUCTION,
            key="prior_attempts",
        )
    ]
    for number, attempt in enumerate(relevant, 1):
        sections.append(
            Section(
                text=f"Attempt {number} ended with trigger {attempt.trigger}.",
                source=Source.INSTRUCTION,
                key="prior_attempt",
            )
        )
        sections.extend(_quoted(attempt.outcome.summary, "prior_attempt.summary"))
    return tuple(sections)


def finish_tool_spec(triggers: Sequence[str]) -> ToolSpec:
    """The schema of ``signal_transition`` for a phase's declared triggers."""
    tool_list: JsonObject = {"type": "array", "items": {"type": "string"}}
    schema: JsonObject = {
        "type": "object",
        "properties": {
            "trigger": {"type": "string", "enum": list(triggers)},
            "reasoning": {"type": "string"},
            "directive": {
                "type": "object",
                "properties": {
                    "hypothesis": {"type": "string"},
                    "required_tools": tool_list,
                    "forbidden_tools": tool_list,
                    "rationale": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
        "required": ["trigger"],
        "additionalProperties": False,
    }
    return ToolSpec(
        name=FINISH_TOOL,
        description="End this phase with one of its transition triggers.",
        input_schema=schema,
    )
