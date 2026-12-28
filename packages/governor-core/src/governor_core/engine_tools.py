"""The engine-side tool facade (architecture 7.8).

An ``EnginePolicy`` calls tools through :class:`EngineTools`, under the
domain's engine role. A missing grant must fail the run, never silently skip
an action, so the facade does two things on a denial:

1. it records the denial on the run's :class:`DenialLedger`, and
2. it raises :class:`~governor_core.ports.tools.ToolAuthorizationError`.

A hook can catch the error, but it cannot undo the record. The engine runs
every policy hook through :func:`run_policy_hook`, which fails the run with
:class:`MissingGrantError` when the ledger holds a denial, whatever the hook
returned or raised.

At preflight, before any paid call, the engine also calls
:func:`verify_declared_tools`, which catches a gateway configuration that was
not recompiled for the policy's declared tools.

The ledger is per run and in memory. The engine (1.4) persists its denials
with the run's records.
"""

from __future__ import annotations

import itertools
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict

from governor_core.budget import utc_now
from governor_core.policy.names import QualifiedTool
from governor_core.ports.tools import ToolAuthorizationError, ToolSession, qualified_name
from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec

__all__ = [
    "Denial",
    "DenialLedger",
    "EngineTools",
    "MissingGrantError",
    "check_declared_tools",
    "ensure_no_denials",
    "run_policy_hook",
    "verify_declared_tools",
]


class Denial(BaseModel):
    """One engine tool call the gateway refused."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool: QualifiedTool
    hook: str | None
    """The policy hook that made the call, if it ran under :func:`run_policy_hook`."""
    detail: str = ""
    occurred_at: AwareDatetime


class DenialLedger:
    """The denials recorded on one run. Append-only."""

    def __init__(self) -> None:
        self._denials: list[Denial] = []
        self._hook: str | None = None

    @property
    def denials(self) -> tuple[Denial, ...]:
        return tuple(self._denials)

    @property
    def current_hook(self) -> str | None:
        return self._hook

    def record(self, denial: Denial) -> None:
        self._denials.append(denial)

    @contextmanager
    def running(self, hook: str) -> Iterator[None]:
        """Attribute denials recorded inside the ``with`` block to ``hook``."""
        previous, self._hook = self._hook, hook
        try:
            yield
        finally:
            self._hook = previous


class MissingGrantError(Exception):
    """The engine role lacks a tool the domain's policy needs. The run fails.

    ``denials`` are the recorded denials; ``missing`` are declared tools the
    gateway did not list (from :func:`verify_declared_tools`).
    """

    def __init__(
        self,
        *,
        after: str,
        denials: tuple[Denial, ...] = (),
        missing: frozenset[QualifiedTool] = frozenset(),
    ) -> None:
        self.after = after
        self.denials = denials
        self.missing = missing
        tools = sorted({str(d.tool) for d in denials} | {str(t) for t in missing})
        super().__init__(f"The engine role is missing {', '.join(tools)} (after {after}).")


class EngineTools:
    """Calls tools for the engine under its engine token, recording every denial."""

    def __init__(
        self,
        session: ToolSession,
        ledger: DenialLedger,
        *,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._session = session
        self._ledger = ledger
        self._clock = clock
        self._ids = itertools.count(1)

    async def call(
        self, tool: QualifiedTool | str, arguments: JsonObject | None = None
    ) -> ToolResult:
        """Call ``tool``. Raises :class:`ToolAuthorizationError` on a denial, after recording it.

        A tool's own failure comes back as a result with ``is_error``, as from
        any ``ToolSession``.
        """
        name = tool if isinstance(tool, QualifiedTool) else qualified_name(tool)
        call = ToolCall(id=f"engine-{next(self._ids)}", name=str(name), arguments=arguments or {})
        try:
            return await self._session.call_tool(call)
        except ToolAuthorizationError as exc:
            self._ledger.record(
                Denial(
                    tool=exc.tool,
                    hook=self._ledger.current_hook,
                    detail=exc.detail,
                    occurred_at=self._clock(),
                )
            )
            raise


def ensure_no_denials(ledger: DenialLedger, *, after: str) -> None:
    """Raise :class:`MissingGrantError` if ``ledger`` holds any denial."""
    if ledger.denials:
        raise MissingGrantError(after=after, denials=ledger.denials)


async def run_policy_hook[R](
    ledger: DenialLedger, hook: str, call: Callable[[], Awaitable[R]]
) -> R:
    """Run one ``EnginePolicy`` hook, then fail the run if a denial was recorded.

    A recorded denial wins over anything the hook did: a value it returned,
    an error it caught, or another exception it raised (which is chained as
    the cause).
    """
    try:
        with ledger.running(hook):
            result = await call()
    except MissingGrantError:
        raise
    except Exception as exc:
        if ledger.denials:
            raise MissingGrantError(after=hook, denials=ledger.denials) from exc
        raise
    ensure_no_denials(ledger, after=hook)
    return result


async def verify_declared_tools(
    session: ToolSession,
    declared: Iterable[QualifiedTool],
    *,
    after: str = "preflight tool listing",
    optional: Iterable[QualifiedTool] = (),
) -> frozenset[QualifiedTool]:
    """Fail the run if the gateway does not list every declared tool to the session's token.

    The engine checks its own tools with the engine token, and every role's
    tools with a catalog token (plan 2.4). ``after`` names the check in the error.

    ``optional`` tools are listed if their target is up but never fail the
    run: they are served by a target that fails open (memory-service, plan
    4.4), which the gateway leaves out of a session while it is down. The
    ones not listed are returned, so the caller can log them.
    """
    return check_declared_tools(
        await session.list_tools(), declared, after=after, optional=optional
    )


def check_declared_tools(
    listing: Iterable[ToolSpec],
    declared: Iterable[QualifiedTool],
    *,
    after: str,
    optional: Iterable[QualifiedTool] = (),
) -> frozenset[QualifiedTool]:
    """Raise :class:`MissingGrantError` unless ``listing`` holds every declared tool;
    the ``optional`` tools it does not hold (see :func:`verify_declared_tools`)."""
    listed = {qualified_name(spec.name) for spec in listing}
    missing = frozenset(declared) - listed
    if missing:
        raise MissingGrantError(after=after, missing=missing)
    return frozenset(optional) - listed
