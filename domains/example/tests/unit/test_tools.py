"""The ``notes`` server's tools, through the kit's call handler (the same one MCP calls)."""

import asyncio
from collections.abc import Coroutine
from typing import Any

import mcp_types as types
import pytest

from governor_core.ports.run_store import InMemoryRunStore
from governor_example.config import LaunchOptions
from governor_example.tools import (
    NO_DRAFT,
    NO_NOTES,
    TARGET,
    TARGET_SCORE_KEY,
    UNKNOWN_FACT,
    build_server,
    draft_score,
    fingerprint,
)
from governor_mcp_kit.protocol import ErrorCode
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.server import KitServer

OPTIONS = LaunchOptions(topic="Tides", facts=("The moon pulls the sea.", "Tides come twice a day."))


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


def data(result: types.CallToolResult) -> dict[str, Any]:
    return dict(result.structured_content or {})


async def opened(kit: KitServer, visit: int = 0) -> KitServer:
    result = await kit.call("open_visit", {"visit": visit, "sub": f"run-1/phase-{visit}"})
    assert not result.is_error
    return kit


def test_draft_score_ignores_case_spacing_and_the_final_stop() -> None:
    facts = ("The moon pulls the sea.", "Tides come twice a day.")
    assert draft_score(facts, "the  MOON pulls the sea and more") == (0.5, [1])
    assert draft_score(facts, "The moon pulls the sea. Tides come twice a day.") == (1.0, [])
    assert draft_score((), "anything") == (0.0, [])


def test_the_fingerprint_follows_the_subject() -> None:
    same = LaunchOptions(topic="Tides", facts=OPTIONS.facts)
    other = LaunchOptions(topic="Tides", facts=OPTIONS.facts[:1])
    assert fingerprint(OPTIONS) == fingerprint(same) != fingerprint(other)


def test_engine_only_tools_are_marked_in_the_catalog() -> None:
    catalog = build_server(OPTIONS).catalog(TARGET)
    engine_only = {str(t.name) for t in catalog.tools if t.engine_only}
    assert {"notes/inspect", "notes/seed", "notes/report"} <= engine_only
    assert not {"notes/add_note", "notes/write_draft", "notes/score_draft"} & engine_only


def test_a_full_pass_notes_drafts_and_scores() -> None:
    async def body() -> list[types.CallToolResult]:
        kit = await opened(build_server(OPTIONS))
        return [
            await kit.call("add_note", {"fact": 0, "text": "moon"}),
            await kit.call("add_note", {"fact": 1, "text": "twice"}),
            await kit.call("list_notes", {}),
            await kit.call("write_draft", {"text": "The moon pulls the sea."}),
            await kit.call("score_draft", {}),
        ]

    noted, _, listed, drafted, scored = run(body())
    assert data(noted)["notes"] == 1
    assert data(listed)["notes"] == {"0": "moon", "1": "twice"}
    assert not drafted.is_error
    assert data(scored)["score"] == 0.5
    assert data(scored)["missing"] == [1]


@pytest.mark.parametrize(
    ("calls", "code"),
    [
        ([("write_draft", {"text": "Too soon."})], NO_NOTES),
        ([("score_draft", {})], NO_DRAFT),
        ([("add_note", {"fact": 2, "text": "no such fact"})], UNKNOWN_FACT),
    ],
)
def test_refusals_carry_a_structured_code(
    calls: list[tuple[str, dict[str, Any]]], code: str
) -> None:
    async def body() -> types.CallToolResult:
        kit = await opened(build_server(OPTIONS))
        results = [await kit.call(name, args) for name, args in calls]
        return results[-1]

    result = run(body())
    assert result.is_error
    assert data(result)["refusal_code"] == code


def test_fenced_tools_are_refused_between_visits_and_readers_are_not() -> None:
    async def body() -> tuple[types.CallToolResult, types.CallToolResult]:
        kit = build_server(OPTIONS)
        return await kit.call("add_note", {"fact": 0, "text": "x"}), await kit.call(
            "list_facts", {}
        )

    fenced, reader = run(body())
    assert data(fenced)["refusal_code"] == ErrorCode.VISIT_CLOSED
    assert not reader.is_error
    assert data(reader)["facts"] == list(OPTIONS.facts)


def test_inspect_seed_and_report_serve_the_engine() -> None:
    async def body() -> list[types.CallToolResult]:
        kit = build_server(OPTIONS)
        inspected = await kit.call("inspect", {})
        seeded = await kit.call("seed", {"target_score": 0.5})
        kept = await kit.ledger.get(TARGET_SCORE_KEY)
        assert kept == 0.5
        await opened(kit)
        await kit.call("add_note", {"fact": 0, "text": "moon"})
        await kit.call("write_draft", {"text": "The moon pulls the sea."})
        return [inspected, seeded, await kit.call("report", {})]

    inspected, seeded, reported = run(body())
    assert data(inspected)["fingerprint"] == fingerprint(OPTIONS)
    assert data(inspected)["facts"] == 2
    assert not seeded.is_error
    assert data(reported) | {"message": ""} == {
        "message": "",
        "notes": 1,
        "draft": "The moon pulls the sea.",
        "score": 0.5,
    }


def test_a_checkpoint_round_trip_skips_the_seeded_target() -> None:
    store = InMemoryRunStore()

    async def body() -> tuple[dict[str, Any], Any, Any]:
        first = build_server(OPTIONS, files=RunFiles(store, "run-1"))
        await first.call("seed", {"target_score": 0.5})
        await opened(first)
        await first.call("add_note", {"fact": 0, "text": "moon"})
        await first.call("cancel_jobs", {"visit": 0})
        saved = data(
            await first.call("save_checkpoint", {"phase": "Collect", "phase_index": 0, "visit": 0})
        )

        second = build_server(OPTIONS, files=RunFiles(store, "run-2"))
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
        return (
            data(loaded),
            await second.ledger.get(TARGET_SCORE_KEY),
            await second.ledger.get("notes"),
        )

    loaded, target, notes = run(body())
    assert loaded["skipped"] == [TARGET_SCORE_KEY]
    assert target == 0.9
    assert notes == {"0": "moon"}
