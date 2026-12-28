"""A ``Guard`` that redacts personal data with Microsoft Presidio (architecture 7.6, plan 4.1)."""

from importlib.metadata import version

from governor_guard_presidio.guard import (
    DEFAULT_ENTITIES,
    Finding,
    PresidioGuard,
    PresidioSettings,
    replace_spans,
)

__version__ = version("governor-guard-presidio")

__all__ = [
    "DEFAULT_ENTITIES",
    "Finding",
    "PresidioGuard",
    "PresidioSettings",
    "__version__",
    "replace_spans",
]
