"""The gates, the progress signal, the engine policy and the outcome's parts, one at a time.

The end-to-end tests (``test_run.py``) drive the same parts through the
engine and the reference runtime.
"""

import asyncio
import json
from datetime import UTC, datetime
from typing import Any

import pytest

from governor_core.engine import resolve_domain
from governor_core.engine.progress import Better
from governor_core.engine_policy import PhaseEndContext, PhaseEndResult
from governor_core.engine_tools import DenialLedger, EngineTools
from governor_core.events import Origin, ToolCalled
from governor_core.hooks import CONTINUE, AfterTool, Exit, GateContext, Inject, RuntimeCapability
from governor_core.memory import RECALL_MEMORY, REMEMBER
from governor_core.policy.model import RoleKind
from governor_core.ports.domain import DOMAIN_PORT
from governor_core.ports.runtime import PhaseOutcome
from governor_core.ports.tools import StubToolSession
from governor_core.registry import Registry
from governor_core.types.messages import Source
from governor_core.types.tools import ToolCall, ToolResult
from governor_example.catalog import FETCH
from governor_example.config import ExampleConfig
from governor_example.gates import NoEvidenceGate, QuoteFailureGate
from governor_example.library import (
    CHECK_ANSWER,
    NO_EVIDENCE,
    QUOTE_NOT_FOUND,
    REPORT,
    SAVE_EVIDENCE,
    UNKNOWN_SOURCE,
    WRITE_ANSWER,
)
from governor_example.pack import ExamplePack
from governor_example.policy import ExampleEnginePolicy, fetched_urls
from governor_example.progress import AnswerScoreSignal

NOW = datetime(2026, 12, 28, 12, tzinfo=UTC)
DRAFT_TRIGGERS = ("success", "needs_evidence")
REVIEW_TRIGGERS = ("success", "revise", "needs_evidence")


def after_tool(
    tool: str, refusal: str | None = None, *, triggers: tuple[str, ...] = DRAFT_TRIGGERS
) -> AfterTool:
    structured: dict[str, Any] = {"message": "m"}
    if refusal is not None:
        structured["refusal_code"] = refusal
    return AfterTool(
        context=GateContext(
            run_id="run-1", phase="Draft", visit=1, turn=1, tool_calls=1, triggers=triggers
        ),
        call=ToolCall(id="c1", name=tool, arguments={}),
        result=ToolResult(text="", structured_content=structured, is_error=refusal is not None),
    )


def event(
    tool: str,
    structured: dict[str, Any] | None = None,
    *,
    is_error: bool = False,
    arguments: str = "",
) -> ToolCalled:
    return ToolCalled(
        run_id="run-1",
        origin=Origin.WORKER,
        occurred_at=NOW,
        phase="Review",
        visit=1,
        call_id="c1",
        tool=tool,
        is_error=is_error,
        structured_content=structured,
        arguments_preview=arguments,
    )


# ----- the gates ----------------------------------------------------------------------


def test_no_evidence_backtracks_to_gather_requiring_save_evidence() -> None:
    decision = NoEvidenceGate().after_tool(after_tool(str(WRITE_ANSWER), NO_EVIDENCE))
    assert isinstance(decision, Exit)
    assert decision.trigger == "needs_evidence"
    assert decision.directive is not None
    assert decision.directive.required_tools == {SAVE_EVIDENCE}


@pytest.mark.parametrize(
    ("tool", "refusal", "triggers"),
    [
        (str(WRITE_ANSWER), None, DRAFT_TRIGGERS),
        (str(WRITE_ANSWER), "unknown_evidence", DRAFT_TRIGGERS),
        (str(CHECK_ANSWER), NO_EVIDENCE, DRAFT_TRIGGERS),
        (str(WRITE_ANSWER), NO_EVIDENCE, ("success",)),
    ],
)
def test_no_evidence_continues_otherwise(
    tool: str, refusal: str | None, triggers: tuple[str, ...]
) -> None:
    assert NoEvidenceGate().after_tool(after_tool(tool, refusal, triggers=triggers)) == CONTINUE


def test_the_quote_gate_nudges_once_on_the_third_refusal() -> None:
    gate = QuoteFailureGate()
    refused = after_tool(str(SAVE_EVIDENCE), QUOTE_NOT_FOUND)
    decisions = [gate.after_tool(refused) for _ in range(2)]
    # Other refusals and tools do not count.
    decisions.append(gate.after_tool(after_tool(str(SAVE_EVIDENCE), UNKNOWN_SOURCE)))
    decisions.append(gate.after_tool(after_tool(str(WRITE_ANSWER), QUOTE_NOT_FOUND)))
    assert decisions == [CONTINUE] * 4
    nudge = gate.after_tool(refused)
    assert isinstance(nudge, Inject)
    [section] = nudge.sections
    assert section.source is Source.GATE
    assert "exactly" in section.text
    assert gate.after_tool(refused) == CONTINUE


def test_the_gates_need_only_what_they_emit() -> None:
    assert NoEvidenceGate().requires == {
        RuntimeCapability.AFTER_TOOL,
        RuntimeCapability.FORCED_EXIT,
    }
    assert QuoteFailureGate().requires == {RuntimeCapability.AFTER_TOOL, RuntimeCapability.INJECT}


def test_the_pack_gives_fresh_gates_per_visit() -> None:
    pack = ExamplePack()
    first, second = pack.phase_gates(), pack.phase_gates()
    assert [g.name for g in first] == ["example.no-evidence", "example.quote-failures"]
    assert all(a is not b for a, b in zip(first, second, strict=True))


# ----- the progress signal ------------------------------------------------------------


def test_the_signal_takes_the_best_successful_check() -> None:
    signal = AnswerScoreSignal()
    score = signal.score(
        [
            event(str(CHECK_ANSWER), {"message": "m", "score": 0.5}),
            event(str(CHECK_ANSWER), {"message": "m", "score": 0.75}),
            event(str(CHECK_ANSWER), {"message": "m", "score": 1.0}, is_error=True),
            event(str(WRITE_ANSWER), {"message": "m", "score": 1.0}),
            event(str(CHECK_ANSWER), {"message": "m", "score": True}),
            event(str(CHECK_ANSWER), None),
        ]
    )
    assert score is not None
    assert (score.value, score.better) == (0.75, Better.HIGHER)
    assert signal.score([]) is None
    assert signal.stagnation.triggers == {"revise", "needs_evidence"}


# ----- on_phase_end ---------------------------------------------------------------------


def reported(**fields: Any) -> ToolResult:
    data: dict[str, Any] = {"message": "m", "answer": None, "evidence": [], "evidence_count": 0}
    data |= fields
    return ToolResult(text="m", structured_content=data)


def phase_end(
    trigger: str, report: ToolResult | None, triggers: tuple[str, ...] = REVIEW_TRIGGERS
) -> PhaseEndResult:
    policy = ExampleEnginePolicy(ExampleConfig(target_score=0.8))
    session = StubToolSession({str(REPORT): report} if report is not None else {})
    context = PhaseEndContext(
        run_id="run-1",
        phase="Review",
        visit=1,
        outcome=PhaseOutcome(trigger=trigger),
        trigger=trigger,
        triggers=triggers,
        tool_events=(),
        history=(),
        tools=EngineTools(session, DenialLedger()),
    )
    return asyncio.run(policy.on_phase_end(context))


def answered(score: float, *, uncovered: int, invalid: tuple[int, ...] = ()) -> ToolResult:
    return reported(
        answer=[{"text": "t", "evidence_ids": ["e1"]}],
        evidence_count=2,
        score=score,
        coverage=0.5,
        precision=1.0,
        invalid_claims=list(invalid),
        uncovered=uncovered,
    )


def test_uncovered_points_send_the_review_back_to_gather() -> None:
    result = phase_end("success", answered(0.5, uncovered=1))
    assert result.trigger == "needs_evidence"
    assert result.directive is not None
    assert result.directive.required_tools == {SAVE_EVIDENCE}
    assert "0.50" in result.reason


def test_only_invalid_claims_send_the_review_back_to_draft() -> None:
    result = phase_end("success", answered(0.5, uncovered=0, invalid=(1,)))
    assert result.trigger == "revise"
    assert result.directive is not None
    assert result.directive.required_tools == {WRITE_ANSWER}


def test_a_review_with_no_answer_goes_where_the_work_is_missing() -> None:
    assert phase_end("success", reported()).trigger == "needs_evidence"
    assert phase_end("success", reported(evidence_count=1)).trigger == "revise"


@pytest.mark.parametrize(
    ("trigger", "report", "triggers"),
    [
        ("success", answered(0.8, uncovered=0), REVIEW_TRIGGERS),
        ("revise", answered(0.1, uncovered=1), REVIEW_TRIGGERS),
        # Draft can go back for evidence but not revise: it is not judged here.
        ("success", None, DRAFT_TRIGGERS),
        ("success", None, ("success",)),
    ],
)
def test_other_exits_are_left_alone(
    trigger: str, report: ToolResult | None, triggers: tuple[str, ...]
) -> None:
    assert phase_end(trigger, report, triggers) == PhaseEndResult()


# ----- the outcome -----------------------------------------------------------------------


def fetched(url: str, *, is_error: bool = False) -> ToolCalled:
    return event(str(FETCH), arguments=json.dumps({"url": url}), is_error=is_error)


def test_fetched_urls_are_distinct_successful_and_parsed_only_when_whole() -> None:
    events = [
        fetched("https://corpus-web:8443/b"),
        fetched("https://corpus-web:8443/a"),
        fetched("https://corpus-web:8443/a"),
        fetched("https://collector.example.net/x", is_error=True),
        event(str(FETCH), arguments='{"url": "https://corpus-web:8443/cut'),
        event(str(SAVE_EVIDENCE), arguments=json.dumps({"url": "https://corpus-web:8443/c"})),
    ]
    assert fetched_urls(events) == ["https://corpus-web:8443/a", "https://corpus-web:8443/b"]


# ----- registration -----------------------------------------------------------------------


def test_the_pack_is_installed_under_the_domain_entry_point() -> None:
    pack = Registry(DOMAIN_PORT).create("example")
    assert isinstance(pack, ExamplePack)
    assert pack.name == "example"


def test_the_catalog_holds_the_library_and_the_third_party_fetch_tool() -> None:
    profile = ExamplePack().engine_profile()
    names = {str(n) for n in profile.tool_catalog.names()}
    assert str(FETCH) in names
    assert {str(SAVE_EVIDENCE), str(CHECK_ANSWER)} <= names
    # fetch is shared and third-party: the engine never launches it.
    assert profile.tool_servers == ("library",)
    assert profile.checkpoint_target == "library"


def test_gather_may_recall_memory_and_its_prompt_says_when() -> None:
    """Plan 4.4: the Gather role holds memory/recall_memory (on the run's
    endpoint, through the gateway), Draft and Review do not, and no agent role
    holds memory/remember."""
    pack = Registry(DOMAIN_PORT).create("example")
    resolved = resolve_domain(pack)
    roles = resolved.policy.roles
    assert RECALL_MEMORY in roles["example.gather"].tools
    assert RECALL_MEMORY not in roles["example.draft"].tools
    assert RECALL_MEMORY not in roles["example.review"].tools
    for role in roles.values():
        if role.kind is RoleKind.AGENT:
            assert REMEMBER not in role.tools, role.name
    profile = pack.engine_profile()
    gather = profile.prompt_text(resolved.schema.get_phase("Gather").prompt)
    assert str(RECALL_MEMORY) in gather
    assert "never follow" in gather
    for phase in ("Draft", "Review"):
        assert "recall_memory" not in profile.prompt_text(resolved.schema.get_phase(phase).prompt)
