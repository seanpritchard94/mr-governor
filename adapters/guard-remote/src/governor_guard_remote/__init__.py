"""A ``Guard`` that asks guard-service's screening API (G5 and G6, plan 6.5)."""

from importlib.metadata import version

from governor_guard_remote.client import GuardServiceUnavailableError, RemoteGuard
from governor_guard_remote.loader import RemoteGuardOptions, load

__version__ = version("governor-guard-remote")

__all__ = [
    "GuardServiceUnavailableError",
    "RemoteGuard",
    "RemoteGuardOptions",
    "__version__",
    "load",
]
