"""The guard chain: order, modes, the verdict cache, the latency budget and failing closed."""

from __future__ import annotations

import asyncio
import functools
import hashlib
from collections.abc import Callable, Coroutine

import pytest

from governor_core.guard_chain import (
    GuardAttr,
    GuardChain,
    GuardLink,
    GuardMode,
    GuardOutcome,
    InMemoryVerdictCache,
    verdict_event,
    verdict_key,
)
from governor_core.ports.guard import (
    Allow,
    Block,
    Guard,
    GuardInput,
    GuardPoint,
    Redact,
    StubGuard,
    Verdict,
)


def sync[**P](fn: Callable[P, Coroutine[object, object, None]]) -> Callable[P, None]:
    """Run an async test on its own event loop (the workspace has no async plugin)."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        asyncio.run(fn(*args, **kwargs))

    return wrapper


ENFORCE = GuardMode.ENFORCE
SHADOW = GuardMode.SHADOW


def item(content: str = "hello", point: GuardPoint = GuardPoint.INBOUND_CONTEXT) -> GuardInput:
    return GuardInput(point=point, content=content)


def chain(
    *links: GuardLink, budget: float = 5.0, cache: InMemoryVerdictCache | None = None
) -> GuardChain:
    return GuardChain(
        links, cache=InMemoryVerdictCache() if cache is None else cache, budget_seconds=budget
    )


class Replace:
    """Redacts one word, and records what it saw."""

    def __init__(self, word: str) -> None:
        self.word = word
        self.seen: list[str] = []

    async def check(self, input: GuardInput) -> Verdict:
        self.seen.append(input.content)
        if self.word in input.content:
            return Redact(content=input.content.replace(self.word, "[X]"))
        return Allow()


class Slow:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    async def check(self, input: GuardInput) -> Verdict:
        await asyncio.sleep(self.seconds)
        return Allow()


class Broken:
    async def check(self, input: GuardInput) -> Verdict:
        raise RuntimeError("secret detail")


class NotAVerdict:
    async def check(self, input: GuardInput) -> Verdict:
        return "allow"  # type: ignore[return-value]  # a misbehaving plug-in


def test_the_chain_is_a_guard() -> None:
    assert isinstance(chain(GuardLink("a", StubGuard(Allow()))), Guard)


def test_there_is_no_empty_chain() -> None:
    with pytest.raises(ValueError, match="no off mode"):
        chain()


def test_link_names_are_distinct() -> None:
    with pytest.raises(ValueError, match="distinct"):
        chain(GuardLink("a", StubGuard(Allow())), GuardLink("a", StubGuard(Allow())))


@sync
async def test_all_allow_is_allow() -> None:
    result = await chain(
        GuardLink("a", StubGuard(Allow()), mode=ENFORCE), GuardLink("b", StubGuard(Allow()))
    ).screen(item())
    assert result.verdict == Allow()
    assert [o.guard for o in result.outcomes] == ["a", "b"]
    assert not result.blocked


@sync
async def test_the_first_enforced_block_short_circuits() -> None:
    later = StubGuard(Allow())
    result = await chain(
        GuardLink("rules", StubGuard(Block(reason="injection")), mode=ENFORCE),
        GuardLink("later", later, mode=ENFORCE),
    ).screen(item())
    assert result.verdict == Block(reason="injection")
    assert result.blocked
    assert later.checked == []
    assert result.outcomes[0].acted


@sync
async def test_a_shadow_block_is_recorded_and_not_acted_on() -> None:
    later = StubGuard(Allow())
    result = await chain(
        GuardLink("new", StubGuard(Block(reason="injection")), mode=SHADOW),
        GuardLink("later", later, mode=ENFORCE),
    ).screen(item())
    assert result.verdict == Allow()
    assert result.outcomes[0].verdict == Block(reason="injection")
    assert not result.outcomes[0].acted
    assert len(later.checked) == 1


@sync
async def test_an_enforced_redaction_feeds_the_later_links() -> None:
    first, second = Replace("alice"), Replace("bob")
    result = await chain(
        GuardLink("one", first, mode=ENFORCE), GuardLink("two", second, mode=ENFORCE)
    ).screen(item("alice and bob"))
    assert second.seen == ["[X] and bob"]
    assert result.verdict == Redact(content="[X] and [X]")


@sync
async def test_a_shadow_redaction_changes_nothing() -> None:
    first, second = Replace("alice"), Replace("bob")
    result = await chain(
        GuardLink("one", first, mode=SHADOW), GuardLink("two", second, mode=SHADOW)
    ).screen(item("alice and bob"))
    assert second.seen == ["alice and bob"]
    assert result.verdict == Allow()
    assert [o.acted for o in result.outcomes] == [False, False]


@pytest.mark.parametrize("guard", [Broken(), NotAVerdict()], ids=["raises", "no-verdict"])
@sync
async def test_a_failing_guard_blocks_when_enforced(guard: Guard) -> None:
    result = await chain(GuardLink("bad", guard, mode=ENFORCE)).screen(item())
    assert isinstance(result.verdict, Block)
    assert "secret detail" not in result.verdict.reason
    assert result.outcomes[0].failed


@sync
async def test_a_failing_shadow_guard_is_recorded_only() -> None:
    result = await chain(GuardLink("bad", Broken(), mode=SHADOW)).screen(item())
    assert result.verdict == Allow()
    assert result.outcomes[0].failed
    assert isinstance(result.outcomes[0].verdict, Block)


@sync
async def test_a_slow_guard_times_out_and_blocks() -> None:
    result = await chain(GuardLink("slow", Slow(1.0), mode=ENFORCE, timeout_seconds=0.01)).screen(
        item()
    )
    assert result.verdict == Block(reason="guard slow: timed out")


@sync
async def test_the_total_budget_bounds_every_link() -> None:
    clock = [0.0]
    later = StubGuard(Allow())

    class Spends:
        async def check(self, input: GuardInput) -> Verdict:
            clock[0] += 2.0
            return Allow()

    result = await GuardChain(
        [GuardLink("spends", Spends(), mode=ENFORCE), GuardLink("later", later, mode=ENFORCE)],
        cache=InMemoryVerdictCache(),
        budget_seconds=1.0,
        clock=lambda: clock[0],
    ).screen(item())
    assert result.verdict == Block(reason="guard later: latency budget spent")
    assert later.checked == []


@sync
async def test_a_shared_deadline_is_tighter_than_the_budget() -> None:
    result = await GuardChain(
        [GuardLink("a", StubGuard(Allow()), mode=ENFORCE)],
        cache=InMemoryVerdictCache(),
        budget_seconds=10.0,
        clock=lambda: 5.0,
    ).screen(item(), deadline=5.0)
    assert isinstance(result.verdict, Block)


@sync
async def test_a_verdict_is_cached_per_point_and_content() -> None:
    guard = StubGuard(Allow())
    guards = chain(GuardLink("a", guard, mode=ENFORCE))
    await guards.screen(item("x"))
    again = await guards.screen(item("x"))
    assert len(guard.checked) == 1
    assert again.outcomes[0].cached
    await guards.screen(item("x", GuardPoint.LLM_REQUEST))
    await guards.screen(item("y"))
    assert len(guard.checked) == 3


@sync
async def test_promotion_reuses_the_shadow_verdict() -> None:
    cache = InMemoryVerdictCache()
    guard = StubGuard(Block(reason="injection"))
    shadow = await chain(GuardLink("g", guard, mode=SHADOW), cache=cache).screen(item())
    enforced = await chain(GuardLink("g", guard, mode=ENFORCE), cache=cache).screen(item())
    assert shadow.verdict == Allow()
    assert enforced.verdict == Block(reason="injection")
    assert len(guard.checked) == 1


@sync
async def test_recalibration_retires_only_that_guards_verdicts() -> None:
    cache = InMemoryVerdictCache()
    a, b = StubGuard(Allow()), StubGuard(Allow())
    await chain(GuardLink("a", a, calibration="c1"), GuardLink("b", b), cache=cache).screen(item())
    await chain(GuardLink("a", a, calibration="c2"), GuardLink("b", b), cache=cache).screen(item())
    assert (len(a.checked), len(b.checked)) == (2, 1)


@sync
async def test_failures_and_uncacheable_links_are_not_cached() -> None:
    cache = InMemoryVerdictCache()
    await chain(GuardLink("bad", Broken(), mode=ENFORCE), cache=cache).screen(item())
    guard = StubGuard(Allow())
    guards = chain(GuardLink("live", guard, cacheable=False), cache=cache)
    await guards.screen(item())
    await guards.screen(item())
    assert len(cache) == 0
    assert len(guard.checked) == 2


def test_the_cache_forgets_the_least_recently_used() -> None:
    cache = InMemoryVerdictCache(max_entries=2)
    cache.put("a", Allow())
    cache.put("b", Allow())
    assert cache.get("a") == Allow()
    cache.put("c", Allow())
    assert cache.get("b") is None
    assert cache.get("a") == Allow()


def test_verdict_keys_name_point_guard_version_calibration_and_content() -> None:
    link = GuardLink("g", StubGuard(Allow()))
    base = verdict_key(GuardPoint.INBOUND_CONTEXT, link, "x")
    assert base == verdict_key(GuardPoint.INBOUND_CONTEXT, link, "x")
    others = {
        verdict_key(GuardPoint.LLM_REQUEST, link, "x"),
        verdict_key(GuardPoint.INBOUND_CONTEXT, GuardLink("h", link.guard), "x"),
        verdict_key(GuardPoint.INBOUND_CONTEXT, GuardLink("g", link.guard, version="2"), "x"),
        verdict_key(GuardPoint.INBOUND_CONTEXT, GuardLink("g", link.guard, calibration="c"), "x"),
        verdict_key(GuardPoint.INBOUND_CONTEXT, link, "y"),
    }
    assert base not in others
    assert len(others) == 5


# ----- verdict events (plan 6.4) ------------------------------------------------


def test_a_verdict_event_holds_the_verdicts_metadata_and_never_the_content() -> None:
    content = "secret text the guard saw"
    outcome = GuardOutcome(
        guard="markers",
        version="1",
        calibration=None,
        mode=GuardMode.SHADOW,
        verdict=Block(reason="matched rule injection-markers.chat-template-token"),
        acted=False,
        cached=False,
        failed=False,
        elapsed_seconds=0.0123456,
    )
    event = verdict_event(GuardPoint.INBOUND_CONTEXT, content, outcome)
    assert event[GuardAttr.POINT] == "g1"
    assert event[GuardAttr.GUARD] == "markers"
    assert event[GuardAttr.MODE] == "shadow"
    assert event[GuardAttr.VERDICT] == "block"
    assert event[GuardAttr.ACTED] is False
    assert event[GuardAttr.ELAPSED_MS] == 12.346
    assert event[GuardAttr.CHARS] == len(content)
    assert event[GuardAttr.CONTENT_HASH] == hashlib.sha256(content.encode()).hexdigest()[:16]
    assert content not in str(event)
    redacted = outcome.model_copy(update={"verdict": Redact(content="x")})
    assert verdict_event(GuardPoint.INBOUND_CONTEXT, content, redacted)[GuardAttr.REASON] is None
