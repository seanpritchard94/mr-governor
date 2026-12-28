"""The ``governor.guard`` entry point: ``presidio = "governor_guard_presidio.loader:load"``."""

from __future__ import annotations

from governor_core.ports.guard import Guard
from governor_core.registry import AdapterOptions, parse_options
from governor_guard_presidio.guard import PresidioGuard, PresidioSettings

__all__ = ["load"]


def load(options: AdapterOptions) -> Guard:
    """Build a :class:`PresidioGuard` (options: :class:`PresidioSettings`).

    The guard port fails closed, so a missing spaCy model or an entity type
    Presidio does not know stops the service at start.
    """
    return PresidioGuard(parse_options(PresidioSettings, options))
