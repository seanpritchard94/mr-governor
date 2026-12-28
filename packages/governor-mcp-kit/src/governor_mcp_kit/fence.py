"""The visit fence: tool calls that can change the ledger run only inside an open visit.

Open review finding 10: cancelling jobs when a visit ends does not stop the
finished visit's in-flight inline calls, or new calls made with its token,
which is still valid for a few minutes. Either could change the ledger while
the engine takes its checkpoint. So the kit fences visits:

1. The engine calls ``open_visit`` (engine-only) when a visit starts. Until
   then, and after ``cancel_jobs``, every fenced tool (each domain tool,
   unless it is marked unfenced or engine-only) is refused with the error
   code ``visit_closed``.
2. When the visit ends, the engine calls ``cancel_jobs``. The fence closes,
   so new calls are refused; the run's unfinished jobs are cancelled; and
   the call waits for in-flight inline calls to finish. A call still running
   after ``drain_timeout`` has its ledger handle closed, so its writes are
   dropped. Then ``cancel_jobs`` returns, and the ledger is still until the
   next ``open_visit``.

Engine-only tools (seeding, checkpoints) are not fenced: the engine calls
them between visits.

3. From Phase 2 (2.3) the gateway tells the tool server whose token made
   each call (the ``x-mrg-caller-sub`` header, :data:`CALLER_SUB_HEADER`,
   which the gateway sets from the verified token and so overwrites any value
   a client sent). A fenced call that names a caller is refused unless the
   caller is the open visit's ``sub`` or whoever opened the visit (the
   engine's own token). So a finished visit's token, still valid for a few
   minutes, can no longer change the ledger of the next visit. A call with no
   caller (an in-process server, no gateway in front) is checked for an open
   visit only, unless :attr:`VisitFence.require_caller` is set, as a server
   behind the gateway sets it (``MRG_MCP_REQUIRE_CALLER``): then it is refused.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from governor_mcp_kit.ledger import LedgerHandle

__all__ = ["CALLER_SUB_HEADER", "DrainReport", "VisitClosedError", "VisitFence", "VisitOpenError"]

CALLER_SUB_HEADER = "x-mrg-caller-sub"
"""The header the gateway sets to the calling token's ``sub`` (plan 2.3)."""


class VisitClosedError(RuntimeError):
    """A fenced call arrived while no visit is open."""


class VisitOpenError(RuntimeError):
    """``open_visit`` named a new visit while another is still open."""


@dataclass(frozen=True, slots=True)
class DrainReport:
    finished: int
    """Calls in flight at the close that finished before the drain timeout (some before the drain began)."""
    abandoned: int
    """Calls still running at the timeout, whose ledger handles were closed."""


class VisitFence:
    """Tracks the open visit and the fenced calls in flight. Runs on the server's event loop."""

    def __init__(self, *, require_caller: bool = False) -> None:
        self.require_caller = require_caller
        """Refuse a fenced call that names no caller (a server behind the gateway)."""
        self._visit: int | None = None
        self._sub: str | None = None
        self._opener: str | None = None
        self._in_flight: set[LedgerHandle] = set()
        self._at_close: set[LedgerHandle] = set()
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def visit(self) -> int | None:
        """The open visit's number, or ``None`` while the fence is closed."""
        return self._visit

    @property
    def sub(self) -> str | None:
        """The open visit's token subject (``<run>/phase-<visit>``), for the Phase 2 check."""
        return self._sub

    @property
    def is_open(self) -> bool:
        return self._visit is not None

    @property
    def in_flight(self) -> int:
        return len(self._in_flight)

    def open(self, visit: int, sub: str, opener: str | None = None) -> None:
        """Open ``visit`` for token ``sub``; ``opener`` is the caller that opened it.

        Opening the visit that is already open is a no-op.
        """
        if self._visit is not None and (self._visit, self._sub) != (visit, sub):
            raise VisitOpenError(
                f"visit {self._visit} is still open; close it before opening visit {visit}"
            )
        if self._visit is None:
            self._opener = opener
        self._visit, self._sub = visit, sub

    def close(self) -> int | None:
        """Close the fence; return the visit that was open. New fenced calls are refused.

        The calls in flight at this moment are the ones the next :meth:`drain`
        reports on, even if some finish before it starts (``cancel_jobs``
        cancels the run's jobs in between, which can take a while). Closing a
        fence that is already closed keeps the first close's snapshot, so an
        overlapping ``cancel_jobs`` cannot hide a call from the report.
        """
        visit, self._visit, self._sub, self._opener = self._visit, None, None, None
        if visit is not None:
            self._at_close = set(self._in_flight)
        return visit

    def check(self, caller: str | None = None) -> None:
        """Raise :class:`VisitClosedError` unless a visit is open and ``caller`` may use it.

        ``caller`` is the calling token's ``sub`` as the gateway reported it;
        ``None`` when nothing reported one.
        """
        if self._visit is None:
            raise VisitClosedError(
                "no phase visit is open: the tool server refuses calls between visits"
            )
        if caller is None and self.require_caller:
            raise VisitClosedError(
                "the call names no caller: this server only takes calls the gateway "
                "names (x-mrg-caller-sub)"
            )
        if caller is not None and caller not in (self._sub, self._opener):
            raise VisitClosedError(
                f"the call came from {caller!r}, not from the open visit {self._visit} "
                f"({self._sub!r}): a finished visit's token cannot change the ledger"
            )

    @asynccontextmanager
    async def track(self, handle: LedgerHandle, caller: str | None = None) -> AsyncIterator[None]:
        """Run one fenced inline call: refused if closed, counted while it runs."""
        self.check(caller)
        self._in_flight.add(handle)
        self._idle.clear()
        try:
            yield
        finally:
            self._in_flight.discard(handle)
            if not self._in_flight:
                self._idle.set()

    async def drain(self, timeout: float) -> DrainReport:
        """Wait for in-flight calls; close the handles of any still running at ``timeout``.

        The report counts the calls that were in flight when the fence closed,
        so a call that finished between :meth:`close` and this drain is counted
        as finished. While the fence is closed no call can join the set.
        """
        started = len(self._at_close | self._in_flight)
        try:
            async with asyncio.timeout(timeout):
                await self._idle.wait()
        except TimeoutError:
            pass
        stuck = list(self._in_flight)
        for handle in stuck:
            await handle.close()
        self._at_close = set()
        return DrainReport(finished=started - len(stuck), abandoned=len(stuck))
