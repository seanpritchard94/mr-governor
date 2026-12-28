"""The tools on their own: scope from the token, engine-only writes, redaction, failures."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import mcp_types as types
import pytest

from governor_core.memory import MEMORY_CATALOG, MEMORY_TARGET, REMEMBER
from governor_core.ports.guard import Allow, Block, GuardInput, Redact, StubGuard, Verdict
from governor_core.ports.memory import MemoryItem
from governor_memory_service.tools import MemoryTools
from governor_testkit.guards import AllowingGuard
from governor_testkit.memory import InMemoryMemoryStore

if TYPE_CHECKING:
    from tests.conftest import Tokens  # the fixture's type only

SCOPE = "example:fp-1"


class EmailGuard:
    """Redacts one address wherever it appears, as Presidio would."""

    def __init__(self) -> None:
        self.checked: list[GuardInput] = []

    async def check(self, input: GuardInput) -> Verdict:
        self.checked.append(input)
        if "ann@corp.com" in input.content:
            return Redact(content=input.content.replace("ann@corp.com", "<EMAIL_ADDRESS>"))
        return Allow()


class BrokenGuard:
    async def check(self, input: GuardInput) -> Verdict:
        raise RuntimeError("the NER model is gone")


def tools(tokens: Tokens, store: InMemoryMemoryStore, guard: Any = None) -> MemoryTools:
    return MemoryTools(
        store=store,
        guard=guard or EmailGuard(),
        classifier=AllowingGuard(),  # G5's classifier is test_classifier.py's subject
        verifier=tokens.verifier(),
    )


def call(
    t: MemoryTools, name: str, args: dict[str, Any], token: str | None
) -> types.CallToolResult:
    header = f"Bearer {token}" if token is not None else None
    return asyncio.run(t.call(name, args, authorization=header))


def code(result: types.CallToolResult) -> str:
    assert result.is_error, result
    assert result.structured_content is not None
    return str(result.structured_content["refusal_code"])


def remember_args(**changes: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "content": "age uses '?' as a null marker",
        "kind": "lesson",
        "evidence": {"phase": "Cleaning", "tools": ["notes/list_facts"]},
        "idempotency_key": "run-1/Cleaning/1",
        "source_hash": "c0ffee",
    }
    return {**args, **changes}


def test_the_engine_writes_and_a_phase_token_of_the_same_scope_recalls(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = tools(tokens, store)
    written = call(t, "remember", remember_args(), tokens.mint())
    assert not written.is_error, written
    assert written.structured_content is not None
    item_id = written.structured_content["id"]

    recalled = call(t, "recall_memory", {"query": "null marker"}, tokens.phase())
    assert not recalled.is_error
    assert recalled.structured_content is not None
    items = recalled.structured_content["items"]
    assert [i["id"] for i in items] == [item_id]
    assert items[0]["content"] == "age uses '?' as a null marker"
    assert items[0]["source_hash"] == "c0ffee"
    assert "not instructions" in recalled.content[0].text  # type: ignore[union-attr]
    (stored,) = store.items.values()
    assert stored.scope == SCOPE


def test_the_scope_is_the_tokens_and_cannot_be_passed(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    asyncio.run(
        store.add(
            MemoryItem(
                scope="example:other", kind="lesson", content="null marker", idempotency_key="x/1"
            )
        )
    )
    t = tools(tokens, store)
    assert call(
        t, "recall_memory", {"query": "null marker"}, tokens.phase()
    ).structured_content == {
        "message": "No memories recalled.",
        "items": [],
    }
    other = tokens.phase(mem_scope="example:other")
    hits = call(t, "recall_memory", {"query": "null marker"}, other).structured_content
    assert hits is not None and len(hits["items"]) == 1
    asked = call(t, "recall_memory", {"query": "x", "scope": "example:other"}, tokens.phase())
    assert code(asked) == "invalid_params"
    assert code(call(t, "remember", remember_args(scope="example:other"), tokens.mint())) == (
        "invalid_params"
    )


def test_a_token_without_a_scope_may_neither_recall_nor_write(tokens: Tokens) -> None:
    t = tools(tokens, InMemoryMemoryStore())
    assert code(call(t, "recall_memory", {"query": "x"}, tokens.phase(mem_scope=None))) == (
        "no_memory_scope"
    )
    assert code(call(t, "remember", remember_args(), tokens.mint(mem_scope=None))) == (
        "no_memory_scope"
    )


@pytest.mark.parametrize("token", [None, "garbage"])
def test_no_valid_token_no_call(tokens: Tokens, token: str | None) -> None:
    store = InMemoryMemoryStore()
    t = tools(tokens, store)
    assert code(call(t, "remember", remember_args(), token)) == "unauthenticated"
    assert code(call(t, "recall_memory", {"query": "x"}, token)) == "unauthenticated"
    assert store.items == {}


def test_only_the_engine_writes(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = tools(tokens, store)
    assert code(call(t, "remember", remember_args(), tokens.phase())) == "forbidden"
    # An engine subject of another run is still not this token's engine.
    odd = tokens.mint(sub="run-2/engine")
    assert code(call(t, "remember", remember_args(), odd)) == "forbidden"
    assert store.items == {}


def test_the_idempotency_key_belongs_to_the_tokens_run(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = tools(tokens, store)
    for key in ("run-2/Cleaning/1", "run-1", "run-10/Cleaning/1"):
        result = call(t, "remember", remember_args(idempotency_key=key), tokens.mint())
        assert code(result) == "invalid_params", key
    assert store.items == {}


def test_a_second_write_with_the_same_key_stores_once(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = tools(tokens, store)
    first = call(t, "remember", remember_args(), tokens.mint()).structured_content
    again = call(t, "remember", remember_args(), tokens.mint()).structured_content
    assert first is not None and again is not None
    assert first["id"] == again["id"]
    assert len(store.items) == 1


def test_personal_data_is_redacted_in_content_and_evidence_before_it_is_stored(
    tokens: Tokens,
) -> None:
    store = InMemoryMemoryStore()
    guard = EmailGuard()
    t = tools(tokens, store, guard)
    args = remember_args(
        content="ann@corp.com labelled the target",
        evidence={"by": "ann@corp.com", "nested": [{"note": "ask ann@corp.com"}, 3, None]},
    )
    result = call(t, "remember", args, tokens.mint())
    assert result.structured_content is not None
    assert result.structured_content["redactions"] == 3
    (stored,) = store.items.values()
    assert stored.content == "<EMAIL_ADDRESS> labelled the target"
    assert stored.evidence == {
        "by": "<EMAIL_ADDRESS>",
        "nested": [{"note": "ask <EMAIL_ADDRESS>"}, 3, None],
    }
    assert "ann@corp.com" not in repr(store.items)
    assert {c.point.value for c in guard.checked} == {"g5"}
    assert {c.sub for c in guard.checked} == {"run-1/engine"}


def test_a_blocked_write_is_refused(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = tools(tokens, store, StubGuard(Block(reason="poisoned")))
    assert code(call(t, "remember", remember_args(), tokens.mint())) == "blocked"
    assert store.items == {}


def test_a_failing_guard_stores_nothing(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = tools(tokens, store, BrokenGuard())
    assert code(call(t, "remember", remember_args(), tokens.mint())) == "guard_unavailable"
    assert store.items == {}


def test_a_store_that_is_down_is_an_error_for_the_outbox_to_retry(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    store.available = False
    t = tools(tokens, store)
    assert code(call(t, "remember", remember_args(), tokens.mint())) == "memory_unavailable"
    store.available = True
    assert not call(t, "remember", remember_args(), tokens.mint()).is_error


@pytest.mark.parametrize(
    "evidence",
    [{"has space": 1}, {"ok": {"x" * 65: 1}}, {"big": "x" * 20_000}],
)
def test_evidence_keys_are_identifiers_and_its_size_is_bounded(
    tokens: Tokens, evidence: dict[str, Any]
) -> None:
    store = InMemoryMemoryStore()
    t = tools(tokens, store)
    assert code(call(t, "remember", remember_args(evidence=evidence), tokens.mint())) == (
        "invalid_params"
    )
    assert store.items == {}


@pytest.mark.parametrize(
    "changes",
    [{"kind": "Not A Kind"}, {"content": ""}, {"idempotency_key": "run-1/a b"}, {"extra": 1}],
)
def test_bad_arguments_are_refused(tokens: Tokens, changes: dict[str, Any]) -> None:
    t = tools(tokens, InMemoryMemoryStore())
    assert code(call(t, "remember", remember_args(**changes), tokens.mint())) == "invalid_params"


def test_an_unknown_tool_is_refused(tokens: Tokens) -> None:
    t = tools(tokens, InMemoryMemoryStore())
    assert code(call(t, "forget", {}, tokens.mint())) == "unknown_tool"


def test_recall_honours_kinds_and_k(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = tools(tokens, store)
    for n in range(4):
        kind = "warning" if n % 2 else "lesson"
        args = remember_args(
            content=f"scaling note {n}", kind=kind, idempotency_key=f"run-1/EDA/{n}"
        )
        call(t, "remember", args, tokens.mint())
    warnings = call(t, "recall_memory", {"query": "scaling", "kinds": ["warning"]}, tokens.phase())
    assert warnings.structured_content is not None
    assert {i["kind"] for i in warnings.structured_content["items"]} == {"warning"}
    two = call(t, "recall_memory", {"query": "scaling", "k": 2}, tokens.phase())
    assert two.structured_content is not None and len(two.structured_content["items"]) == 2


def test_the_listing_names_both_tools_without_a_scope_argument(tokens: Tokens) -> None:
    listing = {tool.name: tool for tool in tools(tokens, InMemoryMemoryStore()).listing()}
    assert set(listing) == {"recall_memory", "remember"}
    for tool in listing.values():
        assert "scope" not in tool.input_schema["properties"]
        assert tool.input_schema.get("additionalProperties") is False


def test_the_listing_is_the_cores_memory_catalog(tokens: Tokens) -> None:
    listed = {tool.name for tool in tools(tokens, InMemoryMemoryStore()).listing()}
    assert {f"{MEMORY_TARGET}/{name}" for name in listed} == {
        str(t) for t in MEMORY_CATALOG.names()
    }
    assert MEMORY_CATALOG.engine_only() == {REMEMBER}
