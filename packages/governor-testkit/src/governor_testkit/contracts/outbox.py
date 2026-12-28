"""The ``MemoryOutbox`` contract (plan 4.3): keys stored once, due order, and settled states.

The engine's outbox is not a registry port (the engine's composition root
picks the SQLite outbox or the in-memory one), but every implementation
runs this suite. A durable one also runs
:meth:`MemoryOutboxContract.test_entries_survive_a_reopen` by overriding
``reopen`` to open the same storage again.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from governor_core.engine.outbox import MemoryOutbox, OutboxItem, OutboxState
from governor_core.types.json import JsonObject
from governor_testkit.contracts._support import run

__all__ = ["MemoryOutboxContract", "outbox_item"]

T0 = datetime(2026, 12, 28, 12, tzinfo=UTC)


def outbox_item(
    seq: int, *, run_id: str = "run-1", phase: str = "Collect", at: datetime = T0
) -> OutboxItem:
    return OutboxItem(
        idempotency_key=f"{run_id}/{phase}/{seq}",
        run_id=run_id,
        role="contract.engine",
        mem_scope="contract:key.a",
        source_hash="hash-a",
        kind="contract.fact",
        content=f"Fact {seq} from {run_id}.",
        evidence={"run": run_id, "phase": phase, "visit": seq},
        created_at=at,
    )


class MemoryOutboxContract:
    @pytest.fixture
    def outbox(self) -> MemoryOutbox:
        """An empty outbox."""
        raise NotImplementedError("override outbox")

    @pytest.fixture
    def reopen(self) -> Callable[[MemoryOutbox], MemoryOutbox] | None:
        """Open the same storage again, or ``None`` for an outbox that is not durable."""
        return None

    def test_satisfies_the_protocol(self, outbox: MemoryOutbox) -> None:
        assert isinstance(outbox, MemoryOutbox)

    def test_an_empty_outbox_has_nothing_due(self, outbox: MemoryOutbox) -> None:
        assert run(outbox.due(T0, 10)) == ()
        assert run(outbox.next_due()) is None
        assert run(outbox.entry("run-1/Collect/0")) is None

    def test_added_items_are_due_now_oldest_first(self, outbox: MemoryOutbox) -> None:
        later, earlier = outbox_item(1, at=T0 + timedelta(seconds=5)), outbox_item(0)
        run(outbox.add([later, earlier]))
        due = run(outbox.due(T0 + timedelta(seconds=5), 10))
        assert [e.item for e in due] == [earlier, later]
        assert all(e.state is OutboxState.PENDING and e.attempts == 0 for e in due)
        assert run(outbox.due(T0, 10))[0].item == earlier, "not yet due: the later one"
        assert len(run(outbox.due(T0, 10))) == 1
        assert run(outbox.next_due()) == T0

    def test_due_honours_the_limit(self, outbox: MemoryOutbox) -> None:
        run(outbox.add([outbox_item(n) for n in range(5)]))
        assert len(run(outbox.due(T0, 3))) == 3

    def test_a_key_is_stored_once(self, outbox: MemoryOutbox) -> None:
        first = outbox_item(0)
        again = first.model_copy(update={"content": "A different text under the same key."})
        run(outbox.add([first]))
        run(outbox.add([again]))
        entry = run(outbox.entry(first.idempotency_key))
        assert entry is not None and entry.item == first
        assert len(run(outbox.due(T0, 10))) == 1

    def test_a_delivered_item_is_never_due_again(self, outbox: MemoryOutbox) -> None:
        item = outbox_item(0)
        run(outbox.add([item]))
        result: JsonObject = {"id": "mem-1", "stored": False, "triage": {"action": "deny"}}
        run(outbox.delivered(item.idempotency_key, result, T0 + timedelta(seconds=1)))
        assert run(outbox.due(T0 + timedelta(days=1), 10)) == ()
        entry = run(outbox.entry(item.idempotency_key))
        assert entry is not None
        assert entry.state is OutboxState.DELIVERED
        assert entry.result == result
        assert entry.settled_at == T0 + timedelta(seconds=1)
        # Adding it again (a replay) changes nothing.
        run(outbox.add([item]))
        assert run(outbox.due(T0 + timedelta(days=1), 10)) == ()

    def test_a_retry_counts_the_attempt_and_waits(self, outbox: MemoryOutbox) -> None:
        item = outbox_item(0)
        run(outbox.add([item]))
        then = T0 + timedelta(seconds=30)
        run(outbox.retry(item.idempotency_key, "memory_unavailable: down", then))
        assert run(outbox.due(T0 + timedelta(seconds=29), 10)) == ()
        (entry,) = run(outbox.due(then, 10))
        assert entry.attempts == 1
        assert entry.last_error == "memory_unavailable: down"
        assert entry.next_attempt_at == then
        assert run(outbox.next_due()) == then

    def test_a_rejected_item_is_kept_but_never_due(self, outbox: MemoryOutbox) -> None:
        item = outbox_item(0)
        run(outbox.add([item]))
        run(outbox.rejected(item.idempotency_key, "blocked: personal data", T0))
        assert run(outbox.due(T0 + timedelta(days=1), 10)) == ()
        entry = run(outbox.entry(item.idempotency_key))
        assert entry is not None
        assert entry.state is OutboxState.REJECTED
        assert entry.last_error == "blocked: personal data"
        assert run(outbox.next_due()) is None

    def test_a_settled_item_is_not_settled_again(self, outbox: MemoryOutbox) -> None:
        item = outbox_item(0)
        run(outbox.add([item]))
        run(outbox.delivered(item.idempotency_key, {"id": "mem-1"}, T0))
        run(outbox.rejected(item.idempotency_key, "late", T0))
        run(outbox.retry(item.idempotency_key, "late", T0))
        entry = run(outbox.entry(item.idempotency_key))
        assert entry is not None
        assert (entry.state, entry.result, entry.attempts) == (
            OutboxState.DELIVERED,
            {"id": "mem-1"},
            1,
        )

    def test_entries_survive_a_reopen(
        self, outbox: MemoryOutbox, reopen: Callable[[MemoryOutbox], MemoryOutbox] | None
    ) -> None:
        if reopen is None:
            pytest.skip("this outbox is not durable")
        pending, delivered = outbox_item(0), outbox_item(1)
        run(outbox.add([pending, delivered]))
        run(outbox.delivered(delivered.idempotency_key, {"id": "mem-1"}, T0))
        again = reopen(outbox)
        assert [e.item for e in run(again.due(T0, 10))] == [pending]
        entry = run(again.entry(delivered.idempotency_key))
        assert entry is not None and entry.state is OutboxState.DELIVERED
