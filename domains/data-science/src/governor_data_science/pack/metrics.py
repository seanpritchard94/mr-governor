"""Metric direction (the progress signal's half of GOVERNOR's ``_is_lower_better``).

GOVERNOR repeated this token rule in ``specialist.py``, ``engine.py`` and
``runner.py``; the pack keeps the one copy.
"""

from __future__ import annotations

from typing import Final

__all__ = ["LOWER_IS_BETTER_TOKENS", "better", "best_of", "is_lower_better"]

LOWER_IS_BETTER_TOKENS: Final = (
    "mae",
    "mse",
    "rmse",
    "msle",
    "mape",
    "mase",
    "wape",
    "loss",
    "error",
    "deviance",
)
"""A metric whose name holds one of these is lower-is-better; every other metric is higher-is-better.

GOVERNOR's list stopped at ``deviance``, so ``rmsle`` (forecasting's default
metric) and ``mape`` counted as higher-is-better. ``msle`` covers ``rmsle``,
and ``mape`` covers ``smape``.
"""


def is_lower_better(metric: str) -> bool:
    lowered = metric.lower()
    return any(token in lowered for token in LOWER_IS_BETTER_TOKENS)


def better(candidate: float, incumbent: float, metric: str) -> bool:
    """Whether ``candidate`` strictly beats ``incumbent`` on ``metric``."""
    return candidate < incumbent if is_lower_better(metric) else candidate > incumbent


def best_of(values: list[float], metric: str) -> float | None:
    if not values:
        return None
    return min(values) if is_lower_better(metric) else max(values)
