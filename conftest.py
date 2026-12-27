"""Workspace-wide pytest hooks."""

from itertools import pairwise

import pytest

# Spikes are standalone projects and templates are not installed: skip both,
# even under `pytest .`. Paths here are relative to this file.
collect_ignore = ["spikes", "templates"]

# The port contract suites live in the testkit's src/, outside pytest's own
# assertion rewriting (which covers only test modules and conftest files).
pytest.register_assert_rewrite("governor_testkit")


def pytest_itemcollected(item: pytest.Item) -> None:
    """Mark tests under any project's tests/contract/ as port contract suites.

    CI runs them as their own step (`pytest -m contract`), and the unit step
    runs everything else (`pytest -m "not contract"`).
    """
    parts = item.path.relative_to(item.config.rootpath).parts
    if ("tests", "contract") in pairwise(parts):
        item.add_marker(pytest.mark.contract)
