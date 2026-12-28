"""The ``Guard`` contract, against the Presidio guard with its default entities."""

import pytest

from governor_core.ports.guard import Guard
from governor_guard_presidio import PresidioGuard
from governor_testkit.contracts.guard import GuardContract


class TestPresidioGuard(GuardContract):
    @pytest.fixture
    def guard(self, presidio_guard: PresidioGuard) -> Guard:
        return presidio_guard
