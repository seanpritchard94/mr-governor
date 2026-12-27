"""A per-call timeout."""

from __future__ import annotations

import asyncio

from governor_core.decorators.base import PortCall, Proceed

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

    async def __call__(self, call: PortCall, proceed: Proceed) -> object:
        try:
            async with asyncio.timeout(self.seconds):
                return await proceed()
        except TimeoutError as exc:
            if isinstance(exc, PortTimeoutError):
                raise  # an inner decorator's timeout: keep its details
            raise PortTimeoutError(call, self.seconds) from exc
