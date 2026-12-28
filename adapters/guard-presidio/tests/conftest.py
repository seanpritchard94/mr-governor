"""One guard for the whole session: loading the spaCy model takes seconds."""

import pytest

from governor_guard_presidio import PresidioGuard


@pytest.fixture(scope="session")
def presidio_guard() -> PresidioGuard:
    return PresidioGuard()
