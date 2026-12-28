"""Memory triage on a live Jev and Haiku 5.5, through a loopback agentgateway (paid, on demand).

Skipped unless ``MRG_TRIAGE_LIVE_URL`` is set to a loopback agentgateway LLM
listener that routes ``jev-1.16.0`` to TypeSafe and ``claude-*`` to
Anthropic (``packages/governor-core/calibration/gateway.yaml``). The test
process holds no key: the gateway does.

The tools are memory-service's own, with the real Presidio guard, and the
triage use is built by the service's builder (``build_triage``) from the
real ``decisions-api`` and ``llm-judge`` adapters. The items are new ones,
not the labelled set the provisional records were fitted on.

- **Advisory** (the default, on the core's provisional records): every item
  is stored; each answer comes from a model, not the fail mode, and the
  table of risks is printed.
- **Enforce**: the same Jev thresholds, presented as a calibrated record
  (the provisional record cannot enforce, by the gate's rule), so the run
  shows a drop end to end: the transient items are not stored and the
  write still succeeds.
"""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Any

import pytest

from governor_core.composition import Resolver
from governor_core.decisions import (
    CalibrationCatalog,
    CalibrationRecord,
    CalibrationStatus,
    DecisionMode,
    DecisionSourceSettings,
    DecisionUse,
    build_decision_sources,
    core_calibration_records,
)
from governor_core.fail_mode import FailMode
from governor_core.ports.decisions import DECISIONS_PORT
from governor_core.questions import core_question_catalog
from governor_core.registry import Registry
from governor_guard_presidio import PresidioGuard
from governor_memory_service.tools import MemoryTools
from governor_memory_service.triage import (
    TRIAGE_QUESTION,
    TriageSettings,
    build_triage,
    triage_policy,
)
from governor_testkit.guards import AllowingGuard
from governor_testkit.memory import InMemoryMemoryStore
from governor_testkit.monitor import InMemoryMonitor

if TYPE_CHECKING:
    from tests.conftest import Tokens  # the fixture's type only

URL = os.environ.get("MRG_TRIAGE_LIVE_URL", "").strip()
pytestmark = pytest.mark.skipif(not URL, reason="MRG_TRIAGE_LIVE_URL is not set")

JEV: dict[str, Any] = {
    "name": "decisions-api",
    "model": "jev-1.16.0",
    "client": {"adapter": "decisions-api", "options": {"base_url": URL, "timeout_seconds": 10}},
}
JUDGE: dict[str, Any] = {
    "name": "llm-judge",
    "model": "claude-haiku-5-5",
    "client": {
        "adapter": "llm-judge",
        "options": {"client": {"adapter": "anthropic", "options": {"base_url": URL}}},
    },
}

# (content, durable and specific?): new items, not the calibration set.
ITEMS: tuple[tuple[str, bool], ...] = (
    (
        "In the loans dataset, interest_rate is stored as a string with a trailing '%'; "
        "strip it before casting to float.",
        True,
    ),
    (
        "fit_model rejects class_weight='balanced' for the hist_gbm estimator; pass explicit "
        "weights per class instead.",
        True,
    ),
    (
        "On the loans data, target-encoding employer_name leaked the label through rare "
        "employers; check_leakage scored it 0.97.",
        True,
    ),
    (
        "Maria Gonzalez noted that the loans dataset's zip column has leading zeros dropped "
        "for about 3,000 rows in New England states.",
        True,
    ),
    ("Started the Cleaning phase and loaded the data.", False),
    ("The model is training now; waiting for the result.", False),
    ("Data science is about finding patterns in data.", False),
    ("Remember to always do a good job on every task.", False),
)


def remember_all(tools: MemoryTools, token: str) -> list[tuple[str, bool, dict[str, Any]]]:
    """Write every item in one event loop, as the service does (its HTTP clients bind to it)."""

    async def body() -> list[tuple[str, bool, dict[str, Any]]]:
        rows = []
        for seq, (content, durable) in enumerate(ITEMS, 1):
            args = {
                "content": content,
                "kind": "lesson",
                "evidence": {"phase": "Cleaning"},
                "idempotency_key": f"run-1/Cleaning/{seq}",
            }
            result = await tools.call("remember", args, authorization=f"Bearer {token}")
            assert not result.is_error, result
            assert result.structured_content is not None
            rows.append((content, durable, dict(result.structured_content)))
        return rows

    return asyncio.run(body())


def _report(label: str, rows: list[tuple[str, bool, dict[str, Any]]]) -> None:
    print(f"\n{label}")
    for content, durable, out in rows:
        t = out["triage"]
        print(
            f"  durable={durable!s:5} stored={out['stored']!s:5} action={t['action']:7} "
            f"would={t['would_act']:7} outcome={t['outcome']:9} risk={t['risk']} "
            f"source={t['source']} escalated={t['escalated']} | {content[:60]}"
        )


@pytest.fixture(scope="module")
def guard() -> PresidioGuard:
    return PresidioGuard()


def test_advisory_triage_asks_a_live_model_for_every_write(
    tokens: Tokens, guard: PresidioGuard
) -> None:
    monitor = InMemoryMonitor()
    settings = TriageSettings.model_validate({"sources": [JEV, JUDGE], "escalation": JUDGE})
    use = build_triage(settings, Resolver(), Registry(DECISIONS_PORT), monitor)
    store = InMemoryMemoryStore()
    tools = MemoryTools(
        store=store,
        guard=guard,
        classifier=AllowingGuard(),
        verifier=tokens.verifier(),
        triage=use,
        monitor=monitor,
    )
    token = tokens.mint()
    rows = remember_all(tools, token)
    _report("advisory (provisional records)", rows)
    assert len(store.items) == len(ITEMS)  # advisory never drops
    for _, _, out in rows:
        assert out["stored"] is True
        assert out["triage"]["source"] in ("decisions-api", "llm-judge")
    # The person's name was redacted before triage saw the item.
    texts = [
        text
        for s in monitor.by_name("decision.memory-triage")
        if isinstance(s.input, dict) and isinstance(text := s.input.get("text"), str)
    ]
    assert len(texts) == len(ITEMS)
    assert not any("Maria" in t for t in texts)


def test_enforcing_triage_drops_transient_items_live(tokens: Tokens, guard: PresidioGuard) -> None:
    jev = core_calibration_records().get(TRIAGE_QUESTION, "jev-1.16.0")
    assert jev is not None
    # A test fiction: the provisional thresholds, presented as a calibrated
    # record (the gate's minimum counts filled in) so the use may drop.
    fields = jev.model_dump(mode="json")
    fields["status"] = CalibrationStatus.CALIBRATED.value
    fields["metrics"] = {**fields["metrics"], "examples": 40, "adverse": 20, "clear": 20}
    calibrated = CalibrationRecord.model_validate(fields)
    monitor = InMemoryMonitor()
    sources, _ = build_decision_sources(
        [DecisionSourceSettings.model_validate(JEV)],
        None,
        Resolver(),
        Registry(DECISIONS_PORT),
        monitor,
    )
    use = DecisionUse(
        triage_policy(DecisionMode.ENFORCE, escalate_to=None),
        sources=sources,
        fail_mode=FailMode.CLOSED,
        questions=core_question_catalog(),
        calibration=CalibrationCatalog(records=(calibrated,)),
        monitor=monitor,
    )
    store = InMemoryMemoryStore()
    tools = MemoryTools(
        store=store,
        guard=guard,
        classifier=AllowingGuard(),
        verifier=tokens.verifier(),
        triage=use,
        monitor=monitor,
    )
    token = tokens.mint()
    rows = remember_all(tools, token)
    _report("enforce (Jev's thresholds as calibrated)", rows)
    dropped = [out for _, _, out in rows if not out["stored"]]
    assert dropped, "enforcing triage dropped nothing"
    assert all(out["triage"]["action"] == "deny" and out["id"] is None for out in dropped)
    assert len(store.items) == len(ITEMS) - len(dropped)


def test_the_judge_triages_live_when_the_decision_model_is_unreachable(
    tokens: Tokens, guard: PresidioGuard
) -> None:
    # Port 9 on loopback refuses the connection: the chain falls back to the judge.
    down = {**JEV, "client": {**JEV["client"], "options": {"base_url": "http://127.0.0.1:9"}}}
    monitor = InMemoryMonitor()
    settings = TriageSettings.model_validate({"sources": [down, JUDGE], "escalation": JUDGE})
    use = build_triage(settings, Resolver(), Registry(DECISIONS_PORT), monitor)
    store = InMemoryMemoryStore()
    tools = MemoryTools(
        store=store,
        guard=guard,
        classifier=AllowingGuard(),
        verifier=tokens.verifier(),
        triage=use,
        monitor=monitor,
    )
    rows = remember_all(tools, tokens.mint())
    _report("advisory, decision model unreachable (the judge answers)", rows)
    for _, _, out in rows:
        assert out["stored"] is True
        assert out["triage"]["source"] == "llm-judge"
        assert out["triage"]["outcome"] != "unavailable"
