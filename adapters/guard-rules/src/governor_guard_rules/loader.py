"""The ``governor.guard`` entry points: ``regex`` and ``size-limit``."""

from __future__ import annotations

from governor_core.ports.guard import Guard
from governor_core.registry import AdapterOptions, parse_options
from governor_guard_rules.rules import RegexGuard, RegexSettings
from governor_guard_rules.size import SizeLimitGuard, SizeLimitSettings

__all__ = ["load_regex", "load_size_limit"]


def load_regex(options: AdapterOptions) -> Guard:
    """A :class:`RegexGuard` (options: :class:`RegexSettings`). A bad pattern stops the start."""
    return RegexGuard(parse_options(RegexSettings, options))


def load_size_limit(options: AdapterOptions) -> Guard:
    """A :class:`SizeLimitGuard` (options: :class:`SizeLimitSettings`, ``max_chars`` required)."""
    return SizeLimitGuard(parse_options(SizeLimitSettings, options))
