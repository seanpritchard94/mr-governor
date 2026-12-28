"""The memory-policy interface's values and helpers (plan 4.2)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from governor_core.engine_policy import Proceed
from governor_core.memory import (
    MAX_MEM_SCOPE,
    MAX_MEMORY_CONTENT,
    MAX_SCOPE_KEY,
    MemoryScope,
    check_evidence,
    check_scope_domain,
)
from governor_core.memory_policy import (
    MemoryFact,
    MemoryPolicy,
    MemoryRenderError,
    NullMemoryPolicy,
    PrimingQuery,
    RecalledMemory,
    check_rendered,
    clip,
    framed,
    split_by_source,
)
from governor_core.types.messages import Section, Source


def item(content: str, source_hash: str | None = None, n: int = 1) -> RecalledMemory:
    return RecalledMemory(id=f"m{n}", kind="k", content=content, source_hash=source_hash)


def test_a_scope_becomes_the_domain_prefixed_claim() -> None:
    assert MemoryScope(key="schema.abc").claim("data-science") == "data-science:schema.abc"
    assert Proceed(memory_scope=MemoryScope(key="k")).memory_scope == MemoryScope(key="k")
    assert Proceed().memory_scope is None


@pytest.mark.parametrize("key", ["", "has space", "a/b", "x" * 201])
def test_a_scope_key_is_a_short_identifier(key: str) -> None:
    with pytest.raises(ValidationError):
        MemoryScope(key=key)


def test_a_domain_too_long_for_any_claim_is_refused() -> None:
    longest = "d" * (MAX_MEM_SCOPE - MAX_SCOPE_KEY - 1)
    check_scope_domain(longest)
    assert len(MemoryScope(key="x" * MAX_SCOPE_KEY).claim(longest)) == MAX_MEM_SCOPE
    with pytest.raises(ValueError, match="too long"):
        check_scope_domain(longest + "d")
    with pytest.raises(ValueError, match="too long"):
        MemoryScope(key="k").claim(longest + "d")


@pytest.mark.parametrize(
    "evidence", [{"bad key": 1}, {"ok": [{"bad key": 1}]}, {"big": "y" * 20_000}]
)
def test_check_evidence_refuses_what_memory_service_refuses(evidence: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        check_evidence(evidence)  # type: ignore[arg-type]  # a test value


def test_check_evidence_accepts_nested_identifiers() -> None:
    check_evidence({"run_id": "r", "tools": ["a"], "nested": {"k.1": [1, None]}})


def test_a_source_hash_fits_memory_services_pattern() -> None:
    with pytest.raises(ValidationError):
        MemoryScope(key="k", source_hash="not/allowed")


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "Upper", "content": "x"},
        {"kind": "k", "content": ""},
        {"kind": "k", "content": "x" * (MAX_MEMORY_CONTENT + 1)},
        {"kind": "k", "content": "x", "evidence": {"bad key": 1}},
        {"kind": "k", "content": "x", "evidence": {"ok": [{"bad key": 1}]}},
        {"kind": "k", "content": "x", "evidence": {"big": "y" * 20_000}},
    ],
)
def test_a_fact_must_fit_remember(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        MemoryFact.model_validate(fields)


def test_a_priming_query_names_memory_kinds() -> None:
    assert PrimingQuery(text="q", kinds=frozenset({"ds.model_result"})).k == 5
    with pytest.raises(ValidationError):
        PrimingQuery(text="q", kinds=frozenset({"Not A Kind"}))


def test_the_null_policy_does_nothing() -> None:
    policy = NullMemoryPolicy()
    assert isinstance(policy, MemoryPolicy)
    assert policy.priming_query("P", None) is None
    assert policy.render("P", (item("some recalled text"),), MemoryScope(key="k")) == ()


def test_split_by_source_keeps_recall_order_within_groups() -> None:
    items = (item("a", "h2", 1), item("b", "h1", 2), item("c", None, 3), item("d", "h1", 4))
    same, other = split_by_source(items, "h1")
    assert [i.id for i in same] == ["m2", "m4"]
    assert [i.id for i in other] == ["m1", "m3"]
    assert split_by_source(items, None) == ((), items)


def test_framed_puts_each_text_in_a_memory_section() -> None:
    sections = framed("Fixed intro.", ["one", "two"], key="memory.x")
    assert [s.source for s in sections] == [Source.INSTRUCTION, Source.MEMORY, Source.MEMORY]
    assert framed("Fixed intro.", [], key="memory.x") == ()


def test_check_rendered_catches_recalled_text_in_an_instruction() -> None:
    recalled = (item("first line of the item\nsecond line of the item"),)
    ok = (Section(text="first line of the item", source=Source.MEMORY),)
    check_rendered(ok, recalled)
    whole = (
        Section(
            text="See: first line of the item\nsecond line of the item", source=Source.INSTRUCTION
        ),
    )
    one_line = (Section(text="Remember: second line of the item.", source=Source.GATE),)
    for sections in (whole, one_line):
        with pytest.raises(MemoryRenderError):
            check_rendered(sections, recalled)
    # Short items would match ordinary words, so they are not checked.
    check_rendered((Section(text="ok then", source=Source.INSTRUCTION),), (item("ok"),))


def test_clip() -> None:
    assert clip("abcdef", 10) == "abcdef"
    assert clip("abcdefghijk", 6) == "abc..."
