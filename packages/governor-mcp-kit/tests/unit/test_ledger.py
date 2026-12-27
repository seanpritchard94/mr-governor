"""The state ledger (ported from GOVERNOR's test_state.py and test_jobs.py) and its closing handle."""

import asyncio
from collections.abc import Coroutine
from typing import Any

import pytest

from governor_mcp_kit.ledger import (
    LedgerClosedError,
    LedgerHandle,
    MemoryBackend,
    StateLedger,
    SummaryContext,
)


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


class Table:
    """Duck-typed like a dataframe: a 2-D shape and columns."""

    def __init__(self, rows: int, columns: list[str]) -> None:
        self.shape = (rows, len(columns))
        self.columns = columns


@pytest.fixture
def ledger() -> StateLedger:
    return StateLedger(MemoryBackend())


# ----- ported from GOVERNOR's test_state.py ----------------------------------


def test_put_and_get(ledger: StateLedger) -> None:
    async def body() -> None:
        await ledger.put("x", 42)
        assert await ledger.get("x") == 42

    run(body())


def test_put_replaces_prior_value(ledger: StateLedger) -> None:
    async def body() -> None:
        for value in (1, 2, 3):
            await ledger.put("x", value)
        assert await ledger.get("x") == 3

    run(body())


def test_put_none_clears(ledger: StateLedger) -> None:
    async def body() -> None:
        await ledger.put("x", 99)
        await ledger.put("x", None)
        assert await ledger.get("x") is None

    run(body())


def test_get_missing_key(ledger: StateLedger) -> None:
    with pytest.raises(KeyError):
        run(ledger.get("nope"))


def test_summary_empty(ledger: StateLedger) -> None:
    assert run(ledger.summary()) == "State Ledger: (empty)"


def test_summary_with_items(ledger: StateLedger) -> None:
    async def body() -> str:
        await ledger.put("num", 42)
        await ledger.put("text", "hello")
        return await ledger.summary()

    summary = run(body())
    assert "num (int)" in summary
    assert "text (str)" in summary
    assert "v0" not in summary


def test_list_keys(ledger: StateLedger) -> None:
    async def body() -> list[str]:
        await ledger.put("a", 1)
        await ledger.put("b", 2)
        return await ledger.list_keys()

    assert set(run(body())) == {"a", "b"}


def test_summary_tracks_column_growth(ledger: StateLedger) -> None:
    async def body() -> str:
        await ledger.put("dataset", Table(3, ["a", "b"]))
        await ledger.put("dataset", Table(3, ["a", "b", "c", "d"]))
        return await ledger.summary()

    assert "3 rows × 4 columns (↑ 2 since original 2)" in run(body())


def test_summary_notes_column_shrink(ledger: StateLedger) -> None:
    async def body() -> str:
        await ledger.put("dataset", Table(2, ["a", "b", "c"]))
        await ledger.put("dataset", Table(2, ["a"]))
        return await ledger.summary()

    assert "↓ 2 since original 3" in run(body())


def test_a_server_renders_its_own_keys() -> None:
    """Domain keys (GOVERNOR's README and stale best model) render through the server's renderers."""

    def stale(key: str, value: object, context: SummaryContext) -> str | None:
        if key == "best_model" and context.values.get("_stale"):
            return f"  {key} [STALE: {context.values['_stale']}]"
        return None

    ledger = StateLedger(renderers=[stale])

    async def body() -> str:
        await ledger.put("best_model", object())
        await ledger.put("_stale", "features changed")
        return await ledger.summary()

    assert "best_model [STALE: features changed]" in run(body())


# ----- ported from GOVERNOR's test_jobs.py (MemoryBackend thread safety) ------


def test_concurrent_writes_from_threads() -> None:
    backend = MemoryBackend()

    def write(i: int) -> None:
        asyncio.run(backend.put("key", f"value-{i}"))

    async def body() -> Any:
        await asyncio.gather(*(asyncio.to_thread(write, i) for i in range(100)))
        return await backend.get("key")

    assert run(body()) in {f"value-{i}" for i in range(100)}


def test_concurrent_read_write_from_threads() -> None:
    backend = MemoryBackend()
    errors: list[str] = []

    async def reader() -> None:
        for _ in range(50):
            if not isinstance(await backend.get("key"), str):
                errors.append("unexpected type")

    async def writer() -> None:
        for i in range(50):
            await backend.put("key", f"v{i}")

    async def body() -> None:
        await backend.put("key", "initial")
        await asyncio.gather(
            asyncio.to_thread(asyncio.run, reader()), asyncio.to_thread(asyncio.run, writer())
        )

    run(body())
    assert errors == []


# ----- the handle ---------------------------------------------------------------


def test_a_handle_stages_writes_until_commit(ledger: StateLedger) -> None:
    async def body() -> None:
        handle = LedgerHandle(ledger, label="t")
        await handle.put("a", 1)
        assert await handle.get("a") == 1, "a handle reads its own writes"
        assert "a" in await handle.list_keys()
        with pytest.raises(KeyError):
            await ledger.get("a")
        assert await handle.commit()
        assert await ledger.get("a") == 1
        with pytest.raises(LedgerClosedError):
            await handle.put("b", 2)

    run(body())


def test_a_closed_handle_drops_its_writes_and_refuses_more(ledger: StateLedger) -> None:
    async def body() -> None:
        handle = LedgerHandle(ledger, label="t")
        await handle.put("a", 1)
        await handle.close()
        assert not await handle.commit()
        with pytest.raises(LedgerClosedError):
            await handle.put("a", 2)
        assert await ledger.list_keys() == []

    run(body())


def test_a_commit_applies_every_key_at_once() -> None:
    """Open finding 9: a reader never sees half of a multi-key write."""
    seen: list[tuple[Any, Any]] = []

    class Watching(MemoryBackend):
        async def put_many(self, items: Any) -> None:
            await super().put_many(items)
            seen.append((await self.get("train"), await self.get("flag")))

    ledger = StateLedger(Watching())

    async def body() -> None:
        handle = LedgerHandle(ledger, label="resample")
        await handle.put("train", "resampled")
        await handle.put("flag", True)
        await handle.commit()

    run(body())
    assert seen == [("resampled", True)]
