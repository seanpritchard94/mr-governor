"""What the Presidio guard redacts and what it keeps, offline."""

from __future__ import annotations

import asyncio
import socket
from collections.abc import Iterator

import pytest

from governor_core.ports.guard import GUARD_PORT, Allow, GuardInput, GuardPoint, Redact
from governor_core.registry import AdapterOptionsError, Registry
from governor_guard_presidio import (
    DEFAULT_ENTITIES,
    Finding,
    PresidioGuard,
    PresidioSettings,
    replace_spans,
)


def check(guard: PresidioGuard, text: str) -> Allow | Redact:
    verdict = asyncio.run(guard.check(GuardInput(point=GuardPoint.MEMORY_WRITE, content=text)))
    assert isinstance(verdict, Allow | Redact)  # the guard never blocks
    return verdict


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def refuse(*args: object, **kwargs: object) -> socket.socket:
        raise AssertionError("the guard opened a network connection")

    monkeypatch.setattr(socket, "create_connection", refuse)
    yield


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Write to jane.doe@corp.example.com about it.", "<EMAIL_ADDRESS>"),
        ("Call (212) 555-0199 after five.", "<PHONE_NUMBER>"),
        ("The analyst Maria Garcia labelled these rows.", "<PERSON>"),
        ("Card 4111 1111 1111 1111 was in the notes column.", "<CREDIT_CARD>"),
        ("Requests came from 192.168.10.20 only.", "<IP_ADDRESS>"),
    ],
)
def test_personal_data_is_replaced_by_its_type(
    presidio_guard: PresidioGuard, no_network: None, text: str, found: str
) -> None:
    verdict = check(presidio_guard, text)
    assert isinstance(verdict, Redact)
    assert found in verdict.content


def test_everything_personal_in_one_item_goes(presidio_guard: PresidioGuard) -> None:
    text = "Ask John Smith (john.smith@example.com, +1 415-555-0132) about the id column."
    verdict = check(presidio_guard, text)
    assert isinstance(verdict, Redact)
    for leaked in ("John", "Smith", "john.smith", "555-0132"):
        assert leaked not in verdict.content
    assert verdict.content.endswith("about the id column.")


@pytest.mark.parametrize(
    "text",
    [
        "In dataset X, column age uses '?' as a null marker.",
        "Resampling broke stacking here; LightGBM beat CatBoost with AUC 0.91.",
        "The city column has 40% nulls and the zip column is an identifier.",
        "",
    ],
)
def test_what_a_run_learns_is_kept(presidio_guard: PresidioGuard, text: str) -> None:
    assert check(presidio_guard, text) == Allow()


def test_every_entity_type_is_known_to_presidio(presidio_guard: PresidioGuard) -> None:
    assert presidio_guard.settings.entities == DEFAULT_ENTITIES


def test_an_unknown_entity_type_stops_the_guard_at_start() -> None:
    with pytest.raises(ValueError, match="NOT_AN_ENTITY"):
        PresidioGuard(PresidioSettings(entities=("PERSON", "NOT_AN_ENTITY")))


def test_the_loader_validates_its_options() -> None:
    with pytest.raises(AdapterOptionsError):
        Registry(GUARD_PORT).create("presidio", {"score_threshold": 2})


def test_spans_are_replaced_from_the_end_without_shifting() -> None:
    text = "a bob c eve d"
    found = [Finding(2, 5, "PERSON", 0.9), Finding(8, 11, "PERSON", 0.8)]
    assert replace_spans(text, found) == "a <PERSON> c <PERSON> d"


def test_overlapping_spans_merge_under_the_higher_score() -> None:
    text = "mail bob@x.com now"
    found = [Finding(5, 8, "PERSON", 0.6), Finding(5, 14, "EMAIL_ADDRESS", 1.0)]
    assert replace_spans(text, found) == "mail <EMAIL_ADDRESS> now"
    nested = [Finding(0, 10, "PHONE_NUMBER", 0.7), Finding(3, 6, "US_SSN", 0.5)]
    assert replace_spans("0123456789!", nested) == "<PHONE_NUMBER>!"


def test_no_spans_leaves_the_text() -> None:
    assert replace_spans("nothing here", []) == "nothing here"
