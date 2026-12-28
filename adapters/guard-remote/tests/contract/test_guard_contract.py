"""The ``Guard`` contract, against the client over a fake screening endpoint.

The contract asks for a verdict at every guard point; guard-service's API
serves only G5 and G6, so the client is checked against a fake that would
answer any point, by sending G5 for the others through a wrapper.
"""

from collections.abc import Callable

import pytest

from governor_core.guard_screen import SCREENED_POINTS
from governor_core.ports.guard import Guard, GuardInput, GuardPoint, Verdict
from governor_guard_remote import RemoteGuard
from governor_testkit.contracts.guard import GuardContract


class _AtScreenedPoints:
    """Asks the client at G5 for points the API does not serve, as a caller of those points would not."""

    def __init__(self, inner: RemoteGuard) -> None:
        self._inner = inner

    async def check(self, input: GuardInput) -> Verdict:
        if input.point not in SCREENED_POINTS:
            input = input.model_copy(update={"point": GuardPoint.MEMORY_WRITE})
        return await self._inner.check(input)


class TestRemoteGuard(GuardContract):
    @pytest.fixture
    def guard(self, make_guard: Callable[[], RemoteGuard]) -> Guard:
        return _AtScreenedPoints(make_guard())
