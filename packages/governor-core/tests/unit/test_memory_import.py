"""The backfill values (plan 4.6): run ids, sources and requests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from governor_core.memory_import import (
    MAX_HISTORY_FILE,
    MAX_SOURCES,
    HistoryFormatError,
    HistorySource,
    ImportRequest,
    history_run_id,
)


def test_a_source_runs_id_is_stable_and_safe() -> None:
    assert history_run_id("governor", "2026-04-19-x") == "governor-2026-04-19-x"
    assert history_run_id("governor", "a b/c") == "governor-a-b-c"
    assert len(history_run_id("governor", "x" * 100)) == 109
    assert len(history_run_id("g" * 100, "x" * 100)) == 128
    with pytest.raises(HistoryFormatError):
        history_run_id("-", "x")


@pytest.mark.parametrize(
    "files",
    [
        {"../summary.json": "{}"},
        {".hidden": "{}"},
        {"big.json": "x" * (MAX_HISTORY_FILE + 1)},
    ],
)
def test_a_source_refuses_unsafe_names_and_large_files(files: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        HistorySource(name="run", files=files)


def test_a_source_name_is_a_directory_name() -> None:
    with pytest.raises(ValidationError):
        HistorySource(name="../run", files={})
    assert HistorySource(name="2026-04-19-13-07-46-Titanic-Dataset", files={}).files == {}


def test_a_request_carries_distinct_sources_within_the_limit() -> None:
    one = HistorySource(name="a", files={})
    with pytest.raises(ValidationError, match="once"):
        ImportRequest(sources=(one, one))
    with pytest.raises(ValidationError):
        ImportRequest(sources=())
    many = tuple(HistorySource(name=f"r{n}", files={}) for n in range(MAX_SOURCES + 1))
    with pytest.raises(ValidationError):
        ImportRequest(sources=many)
