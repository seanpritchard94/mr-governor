"""Workspace-wide pytest hooks."""

from itertools import pairwise

import pytest


def pytest_itemcollected(item: pytest.Item) -> None:
    """Mark tests under any project's tests/contract/ as port contract suites.

    CI runs them as their own step (`pytest -m contract`), and the unit step
    runs everything else (`pytest -m "not contract"`).
    """
    if ("tests", "contract") in pairwise(item.path.parts):
        item.add_marker(pytest.mark.contract)
