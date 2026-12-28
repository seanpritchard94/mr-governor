"""G6's screen (plan 6.5): the report's strings and the domain's artifacts, failing closed."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from typing import Any

import pytest

from governor_core.output_guard import (
    CLEARED_ENTRY,
    WITHHELD_OUTCOME_ENTRY,
    WITHHELD_TEXT,
    OutputGuard,
    OutputGuardReport,
    OutputScreen,
    is_withheld_entry,
)
from governor_core.ports.guard import Allow, Block, GuardInput, GuardPoint, Redact, Verdict
from governor_core.ports.run_store import (
    EntryNotFoundError,
    InMemoryRunStore,
    RunStoreError,
    StoredRef,
    StoreTree,
)

RUN = "run-1"
SUB = "run-1/engine"


class Words:
    """Blocks ``LEAK``, redacts an address, fails on ``BOOM``; records each input."""

    def __init__(self) -> None:
        self.seen: list[GuardInput] = []

    async def check(self, input: GuardInput) -> Verdict:
        self.seen.append(input)
        if "BOOM" in input.content:
            raise RuntimeError("guard-service is down")
        if "LEAK" in input.content:
            return Block(reason="g6: leak")
        if "jane@example.com" in input.content:
            return Redact(content=input.content.replace("jane@example.com", "<EMAIL_ADDRESS>"))
        return Allow()


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def artifact(name: str) -> StoredRef:
    return StoredRef(run_id=RUN, tree=StoreTree.ARTIFACTS, name=name)


def record(name: str) -> StoredRef:
    return StoredRef(run_id=RUN, tree=StoreTree.RECORDS, name=name)


@pytest.fixture
def words() -> Words:
    return Words()


@pytest.fixture
def store() -> InMemoryRunStore:
    return InMemoryRunStore()


def test_every_string_is_screened_and_acted_on(words: Words, store: InMemoryRunStore) -> None:
    outcome: dict[str, Any] = {
        "score": 0.9,
        "reached": True,
        "notes": ["Mail jane@example.com for the data", "LEAK the key", "  "],
        "nested": {"label": "fine"},
    }
    screen = OutputScreen(words, store, OutputGuard())
    screened, report = run(screen.outcome(RUN, SUB, outcome))
    assert screened == {
        "score": 0.9,
        "reached": True,
        "notes": ["Mail <EMAIL_ADDRESS> for the data", WITHHELD_TEXT, "  "],
        "nested": {"label": "fine"},
    }
    assert report == OutputGuardReport(
        screened=3,
        redacted=("domain_outcome.notes[0]",),
        withheld=("domain_outcome.notes[1]",),
    )
    assert {(i.point, i.sub) for i in words.seen} == {(GuardPoint.FINAL_OUTPUT, SUB)}
    # The outcome as finalize returned it is kept where the API never serves it.
    kept = json.loads(run(store.read(record(WITHHELD_OUTCOME_ENTRY))))
    assert kept == outcome
    assert is_withheld_entry(WITHHELD_OUTCOME_ENTRY)


def test_a_failing_guard_withholds_its_item(words: Words, store: InMemoryRunStore) -> None:
    screened, report = run(
        OutputScreen(words, store, OutputGuard()).outcome(RUN, SUB, {"a": "BOOM", "b": "ok"})
    )
    assert screened == {"a": WITHHELD_TEXT, "b": "ok"}
    assert report.failed == 1 and report.withheld == ("domain_outcome.a",)


def test_a_clean_outcome_is_unchanged_and_nothing_is_kept(
    words: Words, store: InMemoryRunStore
) -> None:
    outcome: dict[str, Any] = {"notes": ["fine"], "n": 3}
    screened, report = run(OutputScreen(words, store, OutputGuard()).outcome(RUN, SUB, outcome))
    assert screened is outcome
    assert report == OutputGuardReport(screened=1)
    assert run(store.list(RUN, StoreTree.RECORDS)) == ()


def test_keys_that_look_like_paths_do_not_collide(words: Words, store: InMemoryRunStore) -> None:
    outcome: dict[str, Any] = {"a.b": "LEAK", "a": {"b": "fine"}}
    screened, _ = run(OutputScreen(words, store, OutputGuard()).outcome(RUN, SUB, outcome))
    assert screened == {"a.b": WITHHELD_TEXT, "a": {"b": "fine"}}


def test_a_domain_may_skip_its_outcome(words: Words, store: InMemoryRunStore) -> None:
    spec = OutputGuard(screen_outcome=False, artifacts=("*.md",))
    screened, report = run(OutputScreen(words, store, spec).outcome(RUN, SUB, {"x": "LEAK"}))
    assert screened == {"x": "LEAK"} and report == OutputGuardReport()
    assert words.seen == []


def test_artifacts_the_domain_names_are_rewritten_or_withheld(
    words: Words, store: InMemoryRunStore
) -> None:
    files = {
        "report.md": b"Contact jane@example.com",
        "notes/leak.md": b"LEAK everything",
        "clean.md": b"All good",
        "broken.md": b"BOOM",
        "predictions.csv": b"id,y\n1,LEAK",
        "binary.md": b"\xff\xfe\x00",
        "big.md": b"x" * 65,
    }
    for name, data in files.items():
        run(store.write(artifact(name), data))
    spec = OutputGuard(artifacts=("*.md",), max_artifact_bytes=64)
    report = run(OutputScreen(words, store, spec).artifacts(RUN, SUB))

    assert run(store.read(artifact("report.md"))) == b"Contact <EMAIL_ADDRESS>"
    assert run(store.read(artifact("clean.md"))) == b"All good"
    # Data files the domain does not name are left alone.
    assert run(store.read(artifact("predictions.csv"))) == b"id,y\n1,LEAK"
    left = {ref.name for ref in run(store.list(RUN, StoreTree.ARTIFACTS))}
    assert left == {"report.md", "clean.md", "predictions.csv"}
    withheld = {"notes/leak.md", "broken.md", "binary.md", "big.md"}
    for name in withheld:
        kept = run(store.read(record(f"withheld/artifacts/{name}")))
        assert kept == files[name]
    assert report.screened == 6
    assert report.redacted == ("report.md",)
    assert set(report.withheld) == withheld
    assert report.failed == 1
    # Every one was kept, rewritten or moved, so the rest may be served.
    assert report.artifacts_cleared and run(store.read(record(CLEARED_ENTRY))) == b"{}"
    # A binary or oversized artifact is never sent to the guard.
    assert sorted(i.metadata["output"] for i in words.seen) == [
        "artifacts/broken.md",
        "artifacts/clean.md",
        "artifacts/notes/leak.md",
        "artifacts/report.md",
    ]


def test_no_patterns_lists_nothing(words: Words) -> None:
    class Unlistable(InMemoryRunStore):
        async def list(
            self, run_id: str, tree: StoreTree, prefix: str = ""
        ) -> tuple[StoredRef, ...]:
            raise AssertionError("not asked")

    store = Unlistable()
    assert run(OutputScreen(words, store, OutputGuard()).artifacts(RUN, SUB)) == (
        OutputGuardReport()
    )
    # The domain screens none, so its artifacts are cleared as they are.
    assert run(store.read(record(CLEARED_ENTRY))) == b"{}"


def test_an_unlistable_store_is_a_failure_not_a_raise(words: Words) -> None:
    class Broken(InMemoryRunStore):
        async def list(
            self, run_id: str, tree: StoreTree, prefix: str = ""
        ) -> tuple[StoredRef, ...]:
            raise RunStoreError("volume gone")

    spec = OutputGuard(artifacts=("*",))
    store = Broken()
    assert run(OutputScreen(words, store, spec).artifacts(RUN, SUB)) == OutputGuardReport(
        failed=1, artifacts_cleared=False
    )
    with pytest.raises(EntryNotFoundError):
        run(store.read(record(CLEARED_ENTRY)))


@pytest.mark.parametrize("fails", ["read", "delete", "mark"])
def test_an_artifact_the_store_cannot_move_or_a_lost_mark_clears_nothing(
    words: Words, fails: str
) -> None:
    class Failing(InMemoryRunStore):
        async def read(self, ref: StoredRef) -> bytes:
            if fails == "read" and ref.tree is StoreTree.ARTIFACTS:
                raise RunStoreError("read failed")
            return await super().read(ref)

        async def delete(self, ref: StoredRef) -> None:
            if fails == "delete" and ref.tree is StoreTree.ARTIFACTS:
                raise RunStoreError("delete failed")
            await super().delete(ref)

        async def write(self, ref: StoredRef, data: bytes) -> None:
            if fails == "mark" and ref.name == CLEARED_ENTRY:
                raise RunStoreError("write failed")
            await super().write(ref, data)

    store = Failing()
    run(store.write(artifact("leak.md"), b"LEAK"))
    report = run(OutputScreen(words, store, OutputGuard(artifacts=("*.md",))).artifacts(RUN, SUB))
    assert not report.artifacts_cleared
    with pytest.raises(EntryNotFoundError):
        run(store.read(record(CLEARED_ENTRY)))


def test_reset_retires_an_earlier_clearance(words: Words, store: InMemoryRunStore) -> None:
    screen = OutputScreen(words, store, OutputGuard())
    run(screen.artifacts(RUN, SUB))
    run(screen.reset(RUN))
    with pytest.raises(EntryNotFoundError):
        run(store.read(record(CLEARED_ENTRY)))
    run(screen.reset(RUN))  # nothing to retire is fine


def test_a_guard_returning_no_verdict_withholds(store: InMemoryRunStore) -> None:
    class Odd:
        async def check(self, input: GuardInput) -> Verdict:
            return "allow"  # type: ignore[return-value]  # a plug-in that breaks the contract

    screened, report = run(OutputScreen(Odd(), store, OutputGuard()).outcome(RUN, SUB, {"a": "x"}))
    assert screened == {"a": WITHHELD_TEXT} and report.failed == 1
