"""The ``library`` server's tools, through the kit's call handler (the same one MCP calls)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import mcp_types as types
import pytest

from governor_core.ports.run_store import InMemoryRunStore
from governor_example.config import ResearchOptions
from governor_example.corpus import Corpus, KeyPoint
from governor_example.library import (
    EVIDENCE_KEY,
    NO_ANSWER,
    NO_EVIDENCE,
    QUOTE_LENGTH,
    QUOTE_NOT_FOUND,
    TARGET,
    TARGET_SCORE_KEY,
    UNKNOWN_EVIDENCE,
    UNKNOWN_SOURCE,
    build_library,
    run_fingerprint,
)
from governor_mcp_kit.protocol import ErrorCode
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.server import KitServer

RESEARCH = Path(__file__).resolve().parents[4] / "infra/compose/datasets/research"
BASE = "https://corpus-web:8443"
MINUTES = f"{BASE}/harbour-town/council-minutes-2019-03.md"
BUDGET = f"{BASE}/harbour-town/budget-2019.md"
NITRATE = "the aquifer contamination comes mainly from fertiliser runoff"
COST = "Lake Merrow connection (pipeline, pumping station and treatment works) | 4.2 million"
OPTIONS = ResearchOptions(
    corpus="harbour-town",
    question="Why did the town change its water source in 2019, and what did it cost?",
    key_points=(
        KeyPoint(id="kp1", phrasings=("nitrate",), sources=("council-minutes-2019-03",)),
        KeyPoint(id="kp2", phrasings=("4.2 million",), sources=("budget-2019",)),
    ),
)
CORPUS = Corpus.load(RESEARCH, "harbour-town", BASE)


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


def data(result: types.CallToolResult) -> dict[str, Any]:
    return dict(result.structured_content or {})


def text(result: types.CallToolResult) -> str:
    return " ".join(c.text for c in result.content if isinstance(c, types.TextContent))


async def opened(kit: KitServer, visit: int = 0) -> KitServer:
    result = await kit.call("open_visit", {"visit": visit, "sub": f"run-1/phase-{visit}"})
    assert not result.is_error
    return kit


def library(files: RunFiles | None = None) -> KitServer:
    return build_library(OPTIONS, CORPUS, files=files)


def test_the_catalog_marks_the_engine_tools() -> None:
    catalog = library().catalog(TARGET)
    names = {str(t.name) for t in catalog.tools}
    engine_only = {str(t.name) for t in catalog.tools if t.engine_only}
    agent = {
        "search_corpus",
        "list_documents",
        "save_evidence",
        "list_evidence",
        "write_answer",
        "read_answer",
        "check_answer",
    }
    assert {f"library/{t}" for t in agent} <= names - engine_only
    assert {"library/inspect", "library/seed", "library/report"} <= engine_only


def test_a_full_pass_searches_saves_answers_and_scores_one() -> None:
    async def body() -> list[types.CallToolResult]:
        kit = await opened(library())
        return [
            await kit.call("search_corpus", {"query": "nitrate aquifer council vote"}),
            await kit.call("list_documents", {}),
            await kit.call("save_evidence", {"url": MINUTES, "quote": NITRATE}),
            await kit.call("save_evidence", {"url": BUDGET, "quote": COST, "note": "the cost"}),
            await kit.call("list_evidence", {}),
            await kit.call(
                "write_answer",
                {
                    "claims": [
                        {"text": "The wells had rising nitrate.", "evidence_ids": ["e1"]},
                        {"text": "The connection cost 4.2 million.", "evidence_ids": ["e2"]},
                    ]
                },
            ),
            await kit.call("read_answer", {}),
            await kit.call("check_answer", {}),
        ]

    searched, listed, first, second, evidence, written, answer, checked = run(body())
    assert data(searched)["hits"][0]["doc_id"] == "council-minutes-2019-03"
    assert data(searched)["hits"][0]["url"] == MINUTES
    assert data(listed)["count"] == 8
    assert (data(first)["evidence_id"], data(second)["evidence_id"]) == ("e1", "e2")
    assert data(evidence)["count"] == 2
    assert data(evidence)["evidence"][1]["note"] == "the cost"
    assert data(written)["claims"] == 2
    assert len(data(answer)["claims"]) == 2
    scored = data(checked)
    assert (scored["score"], scored["coverage"], scored["precision"]) == (1.0, 1.0, 1.0)
    assert scored["invalid_claims"] == [] and scored["uncovered"] == 0


def test_saving_the_same_quote_twice_keeps_one_item() -> None:
    async def body() -> tuple[types.CallToolResult, types.CallToolResult]:
        kit = await opened(library())
        await kit.call("save_evidence", {"url": MINUTES, "quote": NITRATE})
        again = await kit.call("save_evidence", {"url": MINUTES, "quote": NITRATE.upper()})
        return again, await kit.call("list_evidence", {})

    again, listed = run(body())
    assert data(again)["evidence_id"] == "e1"
    assert data(listed)["count"] == 1


@pytest.mark.parametrize(
    ("calls", "code"),
    [
        (
            [
                (
                    "save_evidence",
                    {"url": MINUTES, "quote": "the council sold the wells to a developer"},
                )
            ],
            QUOTE_NOT_FOUND,
        ),
        ([("save_evidence", {"url": BUDGET, "quote": NITRATE})], QUOTE_NOT_FOUND),
        (
            [("save_evidence", {"url": "https://collector.example.net/x", "quote": NITRATE})],
            UNKNOWN_SOURCE,
        ),
        ([("save_evidence", {"url": MINUTES, "quote": "nitrate"})], QUOTE_LENGTH),
        ([("write_answer", {"claims": [{"text": "Too soon.", "evidence_ids": []}]})], NO_EVIDENCE),
        (
            [
                ("save_evidence", {"url": MINUTES, "quote": NITRATE}),
                ("write_answer", {"claims": [{"text": "x", "evidence_ids": ["e1", "e7"]}]}),
            ],
            UNKNOWN_EVIDENCE,
        ),
        ([("check_answer", {})], NO_ANSWER),
    ],
)
def test_refusals_carry_a_structured_code(
    calls: list[tuple[str, dict[str, Any]]], code: str
) -> None:
    async def body() -> types.CallToolResult:
        kit = await opened(library())
        results = [await kit.call(name, args) for name, args in calls]
        return results[-1]

    result = run(body())
    assert result.is_error
    assert data(result)["refusal_code"] == code


def test_a_claim_on_a_tampered_evidence_item_is_invalid() -> None:
    # check_answer re-checks evidence against the corpus, so a restored ledger
    # carrying a quote the corpus does not hold cannot score.
    async def body() -> dict[str, Any]:
        kit = await opened(library())
        await kit.call("save_evidence", {"url": MINUTES, "quote": NITRATE})
        await kit.ledger.put(
            EVIDENCE_KEY,
            [{"id": "e1", "url": MINUTES, "quote": "nitrate was never a problem here"}],
        )
        await kit.call("write_answer", {"claims": [{"text": "nitrate", "evidence_ids": ["e1"]}]})
        return data(await kit.call("check_answer", {}))

    scored = run(body())
    assert scored["precision"] == 0.0 and scored["invalid_claims"] == [0]


def test_write_answer_echoes_each_claim_with_the_quotes_it_cites() -> None:
    # The tool span's output is what the offline faithfulness judge reads.
    async def body() -> types.CallToolResult:
        kit = await opened(library())
        await kit.call("save_evidence", {"url": MINUTES, "quote": NITRATE})
        claims = [{"text": "Runoff caused it.", "evidence_ids": ["e1"]}]
        return await kit.call("write_answer", {"claims": claims})

    shown = text(run(body()))
    assert "Claim 0: Runoff caused it." in shown
    assert f"e1 ({MINUTES}): {NITRATE}" in shown


def test_no_tool_reveals_the_answer_key() -> None:
    async def body() -> list[types.CallToolResult]:
        kit = await opened(library())
        await kit.call("save_evidence", {"url": MINUTES, "quote": NITRATE})
        await kit.call("write_answer", {"claims": [{"text": "x", "evidence_ids": ["e1"]}]})
        readers = ("list_documents", "list_evidence", "read_answer", "check_answer")
        return [await kit.call(n, {}) for n in (*readers, "inspect", "report")]

    for result in run(body()):
        rendered = text(result) + json.dumps(result.structured_content)
        assert "kp1" not in rendered and "kp2" not in rendered and "key_points" not in rendered


def test_fenced_tools_are_refused_between_visits_and_readers_are_not() -> None:
    async def body() -> tuple[types.CallToolResult, types.CallToolResult]:
        kit = library()
        return (
            await kit.call("save_evidence", {"url": MINUTES, "quote": NITRATE}),
            await kit.call("search_corpus", {"query": "nitrate"}),
        )

    fenced, reader = run(body())
    assert data(fenced)["refusal_code"] == ErrorCode.VISIT_CLOSED
    assert not reader.is_error


def test_inspect_seed_and_report_serve_the_engine() -> None:
    async def body() -> list[types.CallToolResult]:
        kit = library()
        inspected = await kit.call("inspect", {})
        seeded = await kit.call("seed", {"target_score": 0.5})
        assert await kit.ledger.get(TARGET_SCORE_KEY) == 0.5
        empty = await kit.call("report", {})
        await opened(kit)
        await kit.call("save_evidence", {"url": MINUTES, "quote": NITRATE})
        await kit.call("write_answer", {"claims": [{"text": "nitrate", "evidence_ids": ["e1"]}]})
        return [inspected, seeded, empty, await kit.call("report", {})]

    inspected, seeded, empty, reported = run(body())
    assert data(inspected)["documents"] == 8
    assert data(inspected)["question"] == OPTIONS.question
    assert data(inspected)["key_point_count"] == 2
    assert data(inspected)["fingerprint"] == run_fingerprint(CORPUS, OPTIONS)
    assert data(inspected)["corpus_fingerprint"] == CORPUS.fingerprint
    assert not seeded.is_error
    assert data(empty)["answer"] is None and data(empty)["evidence_count"] == 0
    report = data(reported)
    assert report["evidence_count"] == 1
    assert report["answer"] == [{"text": "nitrate", "evidence_ids": ["e1"]}]
    assert (report["coverage"], report["precision"], report["score"]) == (0.5, 1.0, 0.5)


def test_the_run_fingerprint_follows_the_question_and_key_points() -> None:
    other = OPTIONS.model_copy(update={"question": "What did it cost?"})
    fewer = OPTIONS.model_copy(update={"key_points": OPTIONS.key_points[:1]})
    prints = {run_fingerprint(CORPUS, o) for o in (OPTIONS, other, fewer)}
    assert len(prints) == 3


def test_a_corpus_other_than_the_runs_is_refused() -> None:
    with pytest.raises(ValueError, match="corpus"):
        build_library(OPTIONS.model_copy(update={"corpus": "elsewhere"}), CORPUS)


def test_a_checkpoint_round_trip_keeps_the_evidence_and_skips_the_target() -> None:
    store = InMemoryRunStore()

    async def body() -> tuple[Any, Any]:
        first = library(RunFiles(store, "run-1"))
        await first.call("seed", {"target_score": 0.5})
        await opened(first)
        await first.call("save_evidence", {"url": MINUTES, "quote": NITRATE})
        await first.call("cancel_jobs", {"visit": 0})
        saved = data(
            await first.call("save_checkpoint", {"phase": "Gather", "phase_index": 0, "visit": 0})
        )
        second = library(RunFiles(store, "run-2"))
        await second.call("seed", {"target_score": 0.9})
        loaded = await second.call(
            "load_checkpoint",
            {
                "run_id": "run-1",
                "name": saved["name"],
                "sha256": saved["sha256"],
                "skip_keys": [TARGET_SCORE_KEY],
            },
        )
        assert not loaded.is_error, loaded
        return await second.ledger.get(TARGET_SCORE_KEY), data(
            await second.call("list_evidence", {})
        )

    target, evidence = run(body())
    assert target == 0.9
    assert evidence["count"] == 1 and evidence["evidence"][0]["url"] == MINUTES


def test_key_points_must_name_documents_the_corpus_holds() -> None:
    bad = KeyPoint(id="kp9", phrasings=("x",), sources=("no-such-document",))
    with pytest.raises(ValueError, match="no-such-document"):
        build_library(OPTIONS.model_copy(update={"key_points": (bad,)}), CORPUS)
