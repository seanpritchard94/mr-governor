"""mr-governor ``Monitor`` adapter: OpenInference spans exported to Arize Phoenix.

Import :mod:`governor_monitor_phoenix.monitor` for the adapter itself; the
package root and the entry-point module stay free of OpenTelemetry imports.
"""

from importlib.metadata import version

__version__ = version("governor-monitor-phoenix")

__all__ = ["__version__"]
