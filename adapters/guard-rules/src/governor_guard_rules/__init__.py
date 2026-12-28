"""Deterministic ``Guard`` adapters: regex rules with allowlists, and size limits (plan 6.2)."""

from importlib.metadata import version

from governor_guard_rules.rules import (
    RULE_SETS,
    RegexGuard,
    RegexSettings,
    Rule,
    RuleAction,
    RuleTimeoutError,
)
from governor_guard_rules.size import SizeLimitGuard, SizeLimitSettings

__version__ = version("governor-guard-rules")

__all__ = [
    "RULE_SETS",
    "RegexGuard",
    "RegexSettings",
    "Rule",
    "RuleAction",
    "RuleTimeoutError",
    "SizeLimitGuard",
    "SizeLimitSettings",
    "__version__",
]
