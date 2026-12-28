"""Token subjects that guard-service tells apart (plan 6.4)."""

from __future__ import annotations

import pytest

from governor_core.engine.tokens import (
    catalog_sub,
    decision_caller_sub,
    engine_sub,
    is_catalog_sub,
    is_engine_sub,
    phase_sub,
)


def test_engine_and_catalog_subjects_are_recognised() -> None:
    assert is_engine_sub(engine_sub("run-1"))
    assert is_catalog_sub(catalog_sub("mrg-catalog-0a1b"))
    assert not is_engine_sub(catalog_sub("run-1"))
    assert not is_catalog_sub(engine_sub("run-1"))


@pytest.mark.parametrize("sub", ["engine", "/engine", "catalog", "/catalog", "run-1/engine-2", ""])
def test_a_bare_or_lookalike_subject_is_neither(sub: str) -> None:
    assert not is_engine_sub(sub)
    assert not is_catalog_sub(sub)


def test_a_phase_subject_is_neither() -> None:
    sub = phase_sub("run-1", 0)
    assert not is_engine_sub(sub) and not is_catalog_sub(sub)


def test_a_decision_caller_has_a_subject_of_its_own() -> None:
    sub = decision_caller_sub("guard-service")
    assert sub == "guard-service/decisions"
    assert not is_engine_sub(sub) and not is_catalog_sub(sub)
