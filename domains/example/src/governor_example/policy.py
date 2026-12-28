"""The research domain's engine policy (architecture 7.8, research-domain spec section 6).

- ``preflight`` inspects the run through the engine-only ``inspect`` tool,
  halts with ``empty_corpus``, ``no_question`` or ``no_key_points`` when the
  run cannot be answered or scored, and otherwise seeds the target score and
  returns the run's fingerprint (corpus, question and answer key), which
  selects a checkpoint on resume, and the memory scope
  (:func:`governor_example.memory.memory_scope`: the question on its corpus).
- ``on_phase_start`` adds the target score as an instruction and the
  question as quoted tool output (it comes from the run's inputs through a
  tool result, so it keeps that source and G1 screens it like any input).
- ``on_phase_end`` checks a Review visit's ``success`` against the target,
  with the engine-only ``report`` (the library's own score, whether or not
  the agent called ``check_answer``). Under the target it becomes
  ``needs_evidence`` when key points are uncovered (or nothing was saved),
  with a directive requiring ``save_evidence`` in Gather, and ``revise``
  when only claims are invalid (or no answer was written), with a directive
  requiring ``write_answer`` in Draft.
- ``finalize`` builds the ``domain_outcome`` from ``report``, the visits'
  scores and the distinct URLs the visits fetched (from their ``fetch/fetch``
  tool-call events: the library never sees those calls). That list is
  worker-reported and covers only this process's visits, so it may be
  partial on a resumed run; it is outcome data, never the audit record (the
  gateway's log is). Never the key points, which no tool returns.

The policy keeps no state between hooks, so one instance serves any number
of runs. That is why ``on_phase_start`` asks ``inspect`` for the question on
every visit rather than keeping what ``preflight`` read.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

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
from governor_core.events import ToolCalled
from governor_core.policy.names import QualifiedTool
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject, JsonValue
from governor_core.types.messages import Section, Source
from governor_example.catalog import FETCH
from governor_example.config import ExampleConfig
from governor_example.gates import NEEDS_EVIDENCE, REVISE
from governor_example.library import INSPECT, REPORT, SAVE_EVIDENCE, SEED, WRITE_ANSWER
from governor_example.memory import memory_scope

__all__ = ["ExampleEnginePolicy", "ExampleToolError", "fetched_urls"]

SUCCESS = "success"
EMPTY_CORPUS = "empty_corpus"
NO_QUESTION = "no_question"
NO_KEY_POINTS = "no_key_points"
INSPECT_FAILED = "inspect_failed"


class ExampleToolError(RuntimeError):
    """An engine-only tool failed or answered in an unexpected shape."""


class _Reply(BaseModel):
    # The kit puts the message in the structured content too.
    model_config = ConfigDict(extra="forbid", frozen=True)

    message: str


class _Inspected(_Reply):
    corpus: str = Field(min_length=1)
    documents: NonNegativeInt
    question: str
    key_point_count: NonNegativeInt
    fingerprint: str = Field(min_length=1)
    corpus_fingerprint: str = Field(min_length=1)


class _Seeded(_Reply):
    target_score: float


class _Reported(_Reply):
    answer: list[JsonObject] | None
    evidence: list[JsonObject]
    evidence_count: NonNegativeInt
    # Present only once an answer exists.
    score: float | None = None
    coverage: float | None = None
    precision: float | None = None
    invalid_claims: tuple[int, ...] = ()
    uncovered: NonNegativeInt | None = None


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


def fetched_urls(events: Sequence[ToolCalled]) -> list[str]:
    """The distinct URLs that successful ``fetch/fetch`` calls read, sorted.

    Read from the events' argument previews, for the outcome only (never to
    steer). A preview clipped mid-JSON is skipped rather than guessed at.
    """
    urls: set[str] = set()
    for event in events:
        if event.tool != str(FETCH) or event.is_error:
            continue
        try:
            arguments = json.loads(event.arguments_preview)
        except ValueError:
            continue
        url = arguments.get("url") if isinstance(arguments, dict) else None
        if isinstance(url, str) and url:
            urls.add(url)
    return sorted(urls)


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
        if inspected.documents == 0:
            return Halt(reason=EMPTY_CORPUS, detail={"corpus": inspected.corpus})
        if not inspected.question.strip():
            return Halt(reason=NO_QUESTION, detail={"corpus": inspected.corpus})
        if inspected.key_point_count == 0:
            # Coverage would be 0 whatever the answer, so no run could succeed.
            return Halt(reason=NO_KEY_POINTS, detail={"corpus": inspected.corpus})
        await _call(context.tools, SEED, _Seeded, {"target_score": self._config.target_score})
        return Proceed(
            fingerprint=inspected.fingerprint,
            memory_scope=memory_scope(
                inspected.corpus, inspected.question, inspected.corpus_fingerprint
            ),
        )

    async def on_phase_start(self, context: PhaseStartContext) -> PhaseStartResult:
        inspected = await _call(context.tools, INSPECT, _Inspected)
        return PhaseStartResult(
            sections=(
                Section(
                    text=f"The answer must reach a score of {self._config.target_score:.2f}.",
                    source=Source.INSTRUCTION,
                    key="target_score",
                ),
                Section(text=inspected.question, source=Source.TOOL_RESULT, key="question"),
            )
        )

    async def on_phase_end(self, context: PhaseEndContext) -> PhaseEndResult:
        # Only the phase that can send the answer back for revision judges it.
        if context.trigger != SUCCESS or REVISE not in context.triggers:
            return PhaseEndResult()
        reported = await _call(context.tools, REPORT, _Reported)
        if reported.score is not None and reported.score >= self._config.target_score:
            return PhaseEndResult()
        target = f"{self._config.target_score:.2f}"
        shown = "no answer" if reported.score is None else f"a score of {reported.score:.2f}"
        missing_evidence = (
            reported.evidence_count == 0
            if reported.answer is None
            else bool(reported.uncovered) and NEEDS_EVIDENCE in context.triggers
        )
        if missing_evidence:
            return PhaseEndResult(
                trigger=NEEDS_EVIDENCE,
                directive=BacktrackDirective(
                    required_tools=frozenset({SAVE_EVIDENCE}),
                    rationale=(
                        f"The review claimed success with {shown}, under the target of {target}, "
                        f"and {reported.uncovered or 'some'} point(s) of a complete answer have "
                        "no cited evidence: find and save it."
                    ),
                ),
                reason=f"success with {shown}, under the target, with points uncovered",
            )
        return PhaseEndResult(
            trigger=REVISE,
            directive=BacktrackDirective(
                required_tools=frozenset({WRITE_ANSWER}),
                rationale=(
                    f"The review claimed success with {shown}, under the target of {target}: "
                    "rewrite the answer so every claim cites valid evidence."
                ),
            ),
            reason=f"success with {shown}, under the target, with claims to fix",
        )

    def should_halt(self, context: HaltContext) -> HaltReason | None:
        # The core's stagnation and plateau checks, over the progress
        # signal, are the only early stop this domain needs.
        return None

    async def finalize(self, context: FinalizeContext) -> JsonObject:
        reported = await _call(context.tools, REPORT, _Reported)
        visit_scores = [v.score for v in context.history if v.score is not None]
        sources: list[JsonValue] = list(fetched_urls(context.tool_events))
        answer: JsonValue = list(reported.answer) if reported.answer is not None else None
        return {
            "answer": answer,
            "has_answer": reported.answer is not None,
            "score": reported.score,
            "coverage": reported.coverage,
            "precision": reported.precision,
            "uncovered": reported.uncovered,
            "evidence_count": reported.evidence_count,
            "fetched_sources": sources,
            "best_visit_score": max(visit_scores) if visit_scores else None,
            "target_score": self._config.target_score,
            "reached_target": (
                reported.score is not None and reported.score >= self._config.target_score
            ),
        }
