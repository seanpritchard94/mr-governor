"""A per-call timeout."""

from __future__ import annotations

import asyncio

from governor_core.decorators.base import CallNext, PortCall

__all__ = ["PortTimeoutError", "Timeout"]


class PortTimeoutError(TimeoutError):
    """A port call took longer than its timeout and was cancelled."""

    def __init__(self, call: PortCall, seconds: float) -> None:
        self.call = call
        self.seconds = seconds
        super().__init__(f"{call.port}.{call.method} timed out after {seconds:g}s")


class Timeout:
    """Cancel a call that runs longer than ``seconds``."""

    def __init__(self, seconds: float) -> None:
        if seconds <= 0:
            raise ValueError("a timeout must be positive")
        self.seconds = seconds

    async def __call__(self, call: PortCall, proceed: CallNext) -> object:
        scope = asyncio.timeout(self.seconds)
        try:
            async with scope:
                return await proceed()
        except TimeoutError as exc:
            if not scope.expired():
                raise  # the call's own TimeoutError (or an inner Timeout's): not ours
            raise PortTimeoutError(call, self.seconds) from exc
