"""The ``governor.monitor`` entry point: ``phoenix = "governor_monitor_phoenix.loader:load"``.

This module stays light: OpenTelemetry is imported only when configuration
selects the adapter (architecture section 6, "Registry").
"""

from __future__ import annotations

from governor_core.ports.monitor import Monitor
from governor_core.registry import AdapterOptions, parse_options
from governor_monitor_phoenix.options import PhoenixOptions

__all__ = ["load"]


def load(options: AdapterOptions) -> Monitor:
    """Build a :class:`~governor_monitor_phoenix.monitor.PhoenixMonitor` from its options.

    Bad options raise ``AdapterOptionsError`` (fatal). Any other failure, such
    as a missing CA file, is a failed start, and the registry falls back to
    the null monitor, because observability fails open (principle 5).
    """
    parsed = parse_options(PhoenixOptions, options)
    from governor_monitor_phoenix.monitor import PhoenixMonitor

    return PhoenixMonitor.from_options(parsed)
