"""Shared helpers for the contract suites."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

__all__ = ["run"]


# Any: a coroutine's yield and send types do not matter to asyncio.run.
def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    """Drive one coroutine to completion (the ports' tests use no async plugin)."""
    return asyncio.run(coroutine)
