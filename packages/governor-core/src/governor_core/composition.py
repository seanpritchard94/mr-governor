"""The composition-root helper (architecture principle 7).

A service's entrypoint is its one composition root. It calls :func:`compose`
with its settings class and a ``wire`` function. ``compose`` reads the
configuration once, hands ``wire`` the settings and a :class:`Resolver`, and
returns whatever ``wire`` builds (usually the service's application object),
together with a :class:`StartupReport`::

    def wire(settings: EngineSettings, adapters: Resolver) -> Engine:
        monitor = adapters.resolve(monitors, settings.monitor)
        return Engine(monitor=monitor, bus=EventBus())

    engine, report = compose(EngineSettings, wire)

The resolver works only while ``wire`` runs, so it cannot become a service
locator: a module that needs a port gets it through its constructor.

A fail-closed port that fails to start raises
:class:`~governor_core.errors.AdapterStartError` out of ``compose``, and an
unknown adapter name raises
:class:`~governor_core.errors.UnknownAdapterError`. Both happen before the
service accepts work, so before any paid call.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import ValidationError
from pydantic_settings import SettingsError

from governor_core.config import AdapterSelection, GovernorSettings, unknown_variables
from governor_core.errors import ConfigurationError, StartupError
from governor_core.registry import Registry, Resolution

__all__ = ["AsyncClosable", "Resolver", "StartupReport", "close_if_closable", "compose"]


@runtime_checkable
class AsyncClosable(Protocol):
    """An adapter that holds a resource (an HTTP pool) for the service's life."""

    def aclose(self) -> Awaitable[None]: ...


async def close_if_closable(adapter: object) -> None:
    """At shutdown: close ``adapter`` if it holds something to close. Ports need not say."""
    if isinstance(adapter, AsyncClosable):
        await adapter.aclose()


@dataclass(frozen=True, slots=True)
class StartupReport:
    """What a composition root resolved, including every degraded port.

    A service should surface ``degraded`` (in its health detail, or as a
    span attribute) so a fail-open fallback is visible, not silent.
    """

    resolutions: tuple[Resolution[object], ...]

    @property
    def degraded(self) -> tuple[Resolution[object], ...]:
        return tuple(r for r in self.resolutions if r.degraded)


class Resolver:
    """Resolves adapters from registries while a composition root is wiring."""

    def __init__(self) -> None:
        self._resolutions: list[Resolution[object]] = []
        self._open = True

    def resolve[T](self, registry: Registry[T], selection: AdapterSelection) -> T:
        """Build the adapter ``selection`` names for ``registry``'s port."""
        if not self._open:
            raise StartupError(
                "Adapters are resolved only inside the composition root's wire function."
            )
        resolution = registry.resolve(selection.adapter, selection.options)
        self._resolutions.append(resolution)
        return resolution.instance

    def _close(self) -> StartupReport:
        self._open = False
        return StartupReport(tuple(self._resolutions))


def compose[S: GovernorSettings, R](
    settings_type: type[S],
    wire: Callable[[S, Resolver], R],
) -> tuple[R, StartupReport]:
    """Read ``settings_type`` from the environment and run ``wire`` once.

    A ``GOVERNOR_`` variable that names no setting is a configuration error
    (pydantic-settings alone would ignore it).
    """
    unknown = unknown_variables(settings_type, os.environ)
    if unknown:
        raise ConfigurationError(
            f"Unknown {settings_type.__name__} variables: {', '.join(unknown)}."
        )
    try:
        settings = settings_type()
    except (ValidationError, SettingsError) as exc:
        # SettingsError: a value pydantic-settings could not parse (bad JSON).
        raise ConfigurationError(f"Invalid {settings_type.__name__}: {exc}") from exc
    resolver = Resolver()
    try:
        root = wire(settings, resolver)
    finally:
        report = resolver._close()
    return root, report
