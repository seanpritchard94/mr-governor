"""The ``Guard`` contract, against each deterministic guard."""

import pytest

from governor_core.ports.guard import Guard
from governor_guard_rules import (
    RULE_SETS,
    RegexGuard,
    RegexSettings,
    SizeLimitGuard,
    SizeLimitSettings,
)
from governor_testkit.contracts.guard import GuardContract


class TestRegexGuard(GuardContract):
    @pytest.fixture
    def guard(self) -> Guard:
        return RegexGuard(RegexSettings(rule_sets=tuple(RULE_SETS)))


class TestSizeLimitGuard(GuardContract):
    @pytest.fixture
    def guard(self) -> Guard:
        return SizeLimitGuard(SizeLimitSettings(max_chars=16))
