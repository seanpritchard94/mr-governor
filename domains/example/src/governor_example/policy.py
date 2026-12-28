"""The example domain's engine policy (architecture 7.8).

- ``preflight`` inspects the subject through the engine-only ``inspect``
  tool, halts with ``no_facts`` when there is nothing to write about, and
  otherwise seeds the run's target score and returns the subject's
  fingerprint, which selects a checkpoint on resume, and the memory scope
  (:func:`governor_example.memory.memory_scope`).
- ``on_phase_start`` adds the target score as an instruction and the topic
  as quoted tool output (the topic comes from the run's inputs through a
  tool result, so it keeps that source).
- ``on_phase_end`` turns a ``success`` exit from a phase that can backtrack
  into ``below_threshold`` when the visit's best draft score is under the
  target, with a directive that requires ``add_note`` in the phase it
  re-enters. It reads the scores from the visit's tool-call events.
- ``finalize`` builds the ``domain_outcome`` from the engine-only ``report``
  tool and the visits' scores.

The policy keeps no state between hooks, so one instance serves any number
of runs. That is why ``on_phase_start`` asks ``inspect`` for the topic on
every visit rather than keeping what ``preflight`` read: one cheap engine
call per visit, instead of per-run state that would need clearing.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError

from governor_core.engine_policy import (
    FinalizeContext,
    Halt,
    HaltContext,
    HaltReason,
    PhaseEndContext,
    PhaseEndResult,
    PhaseStartContext,
    PhaseStartResult,
    PreflightContext,
    PreflightResult,
    Proceed,
)
from governor_core.engine_tools import EngineTools
from governor_core.policy.names import QualifiedTool
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject
from governor_core.types.messages import Section, Source
from governor_example.config import ExampleConfig
from governor_example.gates import BACKTRACK_TRIGGER
from governor_example.memory import memory_scope
from governor_example.progress import draft_scores
from governor_example.tools import ADD_NOTE, INSPECT, REPORT, SEED

__all__ = ["ExampleEnginePolicy", "ExampleToolError"]

SUCCESS = "success"
NO_FACTS = "no_facts"
INSPECT_FAILED = "inspect_failed"


class ExampleToolError(RuntimeError):
    """An engine-only tool failed or answered in an unexpected shape."""


class _Reply(BaseModel):
    # The kit puts the message in the structured content too.
    model_config = ConfigDict(extra="forbid", frozen=True)

    message: str


class _Inspected(_Reply):
    topic: str = Field(min_length=1)
    facts: NonNegativeInt
    fingerprint: str = Field(min_length=1)


class _Seeded(_Reply):
    target_score: float


class _Reported(_Reply):
    notes: NonNegativeInt
    draft: str | None
    score: float | None


async def _call[M: BaseModel](
    tools: EngineTools, tool: QualifiedTool, model: type[M], arguments: JsonObject | None = None
) -> M:
    result = await tools.call(tool, arguments)
    if result.is_error:
        raise ExampleToolError(f"{tool} failed: {result.text}")
    try:
        return model.model_validate(result.structured_content or {})
    except ValidationError as exc:
        raise ExampleToolError(f"{tool} answered in an unexpected shape: {exc}") from exc


class ExampleEnginePolicy:
    def __init__(self, config: ExampleConfig) -> None:
        self._config = config

    @property
    def declared_tools(self) -> frozenset[QualifiedTool]:
        return frozenset({INSPECT, SEED, REPORT})

    async def preflight(self, context: PreflightContext) -> PreflightResult:
        try:
            inspected = await _call(context.tools, INSPECT, _Inspected)
        except ExampleToolError as exc:
            return Halt(reason=INSPECT_FAILED, detail={"error": str(exc)})
        if inspected.facts == 0:
            return Halt(reason=NO_FACTS, detail={"topic": inspected.topic})
        await _call(context.tools, SEED, _Seeded, {"target_score": self._config.target_score})
        return Proceed(
            fingerprint=inspected.fingerprint,
            memory_scope=memory_scope(inspected.topic, inspected.fingerprint),
        )

    async def on_phase_start(self, context: PhaseStartContext) -> PhaseStartResult:
        inspected = await _call(context.tools, INSPECT, _Inspected)
        return PhaseStartResult(
            sections=(
                Section(
                    text=f"The draft must reach a score of {self._config.target_score:.2f}.",
                    source=Source.INSTRUCTION,
                    key="target_score",
                ),
                Section(text=inspected.topic, source=Source.TOOL_RESULT, key="topic"),
            )
        )

    async def on_phase_end(self, context: PhaseEndContext) -> PhaseEndResult:
        if context.trigger != SUCCESS or BACKTRACK_TRIGGER not in context.triggers:
            return PhaseEndResult()
        scores = draft_scores(context.tool_events)
        best = max(scores) if scores else None
        if best is not None and best >= self._config.target_score:
            return PhaseEndResult()
        shown = "no score" if best is None else f"a best score of {best:.2f}"
        return PhaseEndResult(
            trigger=BACKTRACK_TRIGGER,
            directive=BacktrackDirective(
                required_tools=frozenset({ADD_NOTE}),
                rationale=(
                    f"The visit claimed success with {shown}, under the target of "
                    f"{self._config.target_score:.2f}: note the missing facts."
                ),
            ),
            reason=f"success with {shown}, under the target score",
        )

    def should_halt(self, context: HaltContext) -> HaltReason | None:
        # The core's stagnation and plateau checks, over the progress
        # signal, are the only early stop this domain needs.
        return None

    async def finalize(self, context: FinalizeContext) -> JsonObject:
        reported = await _call(context.tools, REPORT, _Reported)
        visit_scores = [v.score for v in context.history if v.score is not None]
        return {
            "notes": reported.notes,
            "has_draft": reported.draft is not None,
            "score": reported.score,
            "best_visit_score": max(visit_scores) if visit_scores else None,
            "target_score": self._config.target_score,
            "reached_target": (
                reported.score is not None and reported.score >= self._config.target_score
            ),
        }
