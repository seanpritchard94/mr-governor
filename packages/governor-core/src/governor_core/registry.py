"""Adapter registries: one generic ``Registry[T]`` per port.

Generalized from GOVERNOR's ``register_monitor`` (architecture section 6,
"Registry"). Each port declares a :class:`Port`: its name, its entry-point
group (``governor.<name>``), whether it fails open or closed, and, for a
fail-open port, its null object.

Adapters register a *loader*: a callable that takes the adapter's options and
returns a ready instance. A distribution publishes one under the port's
entry-point group, for example::

    [project.entry-points."governor.monitor"]
    phoenix = "governor_monitor_phoenix.loader:load"

Discovery reads only distribution metadata. Nothing is imported until
configuration selects an adapter, and then only that adapter's entry-point
module, so a vendor SDK is needed only when it is used. Keep the entry-point
module light and import the SDK inside the loader.

Startup rules (principle 5):

- An unknown name is a :class:`~governor_core.errors.UnknownAdapterError`,
  whatever the port's fail mode.
- A loader that raises :class:`~governor_core.errors.ConfigurationError` (bad
  options, see :func:`parse_options`) is fatal too.
- Any other failure of a known adapter (an import error, a failed connection)
  degrades a fail-open port to its null object, with a warning, and stops a
  fail-closed port with :class:`~governor_core.errors.AdapterStartError`.

Registries are built by composition roots and passed down through
constructors. There is no module-level registry to look up.
"""

from __future__ import annotations

import importlib.metadata
import logging
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol, cast

from pydantic import BaseModel, JsonValue, ValidationError

from governor_core.errors import (
    AdapterStartError,
    ConfigurationError,
    DuplicateAdapterError,
    UnknownAdapterError,
)
from governor_core.fail_mode import FailMode

__all__ = [
    "NULL_ADAPTER",
    "AdapterOptions",
    "AdapterOptionsError",
    "EntryPointLike",
    "EntryPointSource",
    "Loader",
    "Port",
    "Registry",
    "Resolution",
    "installed_entry_points",
    "parse_options",
]

_log = logging.getLogger(__name__)

NULL_ADAPTER = "none"
"""The adapter name that selects a fail-open port's null object."""

_NAME = re.compile(r"^[a-z][a-z0-9_-]*$")

type AdapterOptions = Mapping[str, JsonValue]
"""Adapter-specific options from configuration; the adapter validates them."""

type Loader[T] = Callable[[AdapterOptions], T]
"""Builds a ready adapter from its options. Raise to signal a failed start."""


class EntryPointLike(Protocol):
    """The part of :class:`importlib.metadata.EntryPoint` a registry uses."""

    @property
    def name(self) -> str: ...

    @property
    def value(self) -> str: ...

    def load(self) -> object: ...


type EntryPointSource = Callable[[str], Iterable[EntryPointLike]]
"""Lists the entry points of one group. Injected so tests need no install."""


def installed_entry_points(group: str) -> Iterable[EntryPointLike]:
    """The entry points that installed distributions publish under ``group``."""
    return importlib.metadata.entry_points(group=group)


class AdapterOptionsError(ConfigurationError):
    """An adapter's options failed validation. Always fatal."""

    def __init__(self, model: type[BaseModel], error: ValidationError) -> None:
        self.model = model
        self.error = error
        super().__init__(f"Invalid options for {model.__name__}: {error}")


def parse_options[M: BaseModel](model: type[M], options: AdapterOptions) -> M:
    """Validate ``options`` against an adapter's own options model.

    Loaders should call this first. Give the model ``extra="forbid"`` so a
    typo fails loudly. A validation failure is an
    :class:`AdapterOptionsError`, which the registry never treats as a failed
    start: a wrong option must not quietly turn a fail-open port off.
    """
    try:
        return model.model_validate(dict(options))
    except ValidationError as exc:
        raise AdapterOptionsError(model, exc) from exc


@dataclass(frozen=True, slots=True, kw_only=True)
class Port[T]:
    """A port's registration: its name, fail mode and null object.

    A fail-open port must have a null object, which the name ``"none"``
    selects and failed starts fall back to. A fail-closed port must not have
    one: authorization and guard ports have no "off" mode.
    """

    name: str
    fail_mode: FailMode
    null: Callable[[], T] | None = None

    def __post_init__(self) -> None:
        if not _NAME.match(self.name):
            raise ValueError(f"Port name {self.name!r} must match {_NAME.pattern}.")
        if self.fail_mode is FailMode.OPEN and self.null is None:
            raise ValueError(f"Fail-open port {self.name!r} needs a null object.")
        if self.fail_mode is FailMode.CLOSED and self.null is not None:
            raise ValueError(f"Fail-closed port {self.name!r} must not have a null object.")

    @property
    def entry_point_group(self) -> str:
        """The entry-point group adapters of this port publish under."""
        return f"governor.{self.name}"


@dataclass(frozen=True, slots=True)
class Resolution[T]:
    """The outcome of resolving one adapter: what was asked for and what is used.

    ``degraded`` is true when a fail-open port fell back to its null object;
    ``error`` then holds the failure.
    """

    port: str
    requested: str
    instance: T
    degraded: bool = False
    error: Exception | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class _Registration[T]:
    source: str
    loader: Loader[T] | None = None
    entry_point: EntryPointLike | None = None

    def load(self) -> Loader[T]:
        if self.loader is not None:
            return self.loader
        assert self.entry_point is not None
        loaded = self.entry_point.load()
        if not callable(loaded):
            raise TypeError(f"Entry point {self.entry_point.value!r} is not a loader callable.")
        # The entry point's type cannot be checked at runtime; the port's
        # contract suite is what proves an adapter satisfies T.
        return cast(Loader[T], loaded)


class Registry[T]:
    """The adapters of one port, from explicit registrations and entry points."""

    def __init__(
        self,
        port: Port[T],
        *,
        entry_points: EntryPointSource = installed_entry_points,
        log: logging.Logger = _log,
    ) -> None:
        self._port = port
        self._entry_points = entry_points
        self._log = log
        self._explicit: dict[str, _Registration[T]] = {}
        self._discovered: dict[str, _Registration[T]] | None = None

    @property
    def port(self) -> Port[T]:
        return self._port

    def register(self, name: str, loader: Loader[T]) -> None:
        """Register an in-tree adapter (or a test double) under ``name``."""
        if not _NAME.match(name):
            raise ValueError(f"Adapter name {name!r} must match {_NAME.pattern}.")
        if name == NULL_ADAPTER:
            raise ValueError(f"{NULL_ADAPTER!r} is reserved for the port's null object.")
        existing = self._explicit.get(name) or self._discover().get(name)
        if existing is not None:
            raise DuplicateAdapterError(self._port.name, name, [existing.source, "register()"])
        self._explicit[name] = _Registration(source="register()", loader=loader)

    def names(self) -> list[str]:
        """Every selectable adapter name, sorted. Imports nothing."""
        names = set(self._explicit) | set(self._discover())
        if self._port.null is not None:
            names.add(NULL_ADAPTER)
        return sorted(names)

    def create(self, name: str, options: AdapterOptions | None = None) -> T:
        """Build adapter ``name``, applying the port's fail mode."""
        return self.resolve(name, options).instance

    def resolve(self, name: str, options: AdapterOptions | None = None) -> Resolution[T]:
        """Like :meth:`create`, and also report whether the port degraded."""
        port = self._port
        if name == NULL_ADAPTER and port.null is not None:
            return Resolution(port.name, name, port.null())
        registration = self._explicit.get(name) or self._discover().get(name)
        if registration is None:
            raise UnknownAdapterError(port.name, name, self.names())
        try:
            instance = registration.load()(options or {})
        except ConfigurationError:
            raise
        except Exception as exc:
            if port.null is None:
                raise AdapterStartError(port.name, name) from exc
            self._log.warning(
                "%s adapter %r failed to start (%s: %s). The %s port fails open, "
                "so it continues with its null object.",
                port.name,
                name,
                type(exc).__name__,
                exc,
                port.name,
                exc_info=exc,
            )
            return Resolution(port.name, name, port.null(), degraded=True, error=exc)
        return Resolution(port.name, name, instance)

    def _discover(self) -> dict[str, _Registration[T]]:
        if self._discovered is None:
            found: dict[str, _Registration[T]] = {}
            for ep in self._entry_points(self._port.entry_point_group):
                source = f"entry point {ep.value}"
                previous = found.get(ep.name)
                if previous is not None:
                    if previous.source == source:
                        continue  # the same distribution seen twice on the path
                    raise DuplicateAdapterError(self._port.name, ep.name, [previous.source, source])
                if ep.name == NULL_ADAPTER:
                    raise ConfigurationError(
                        f"{source} uses the reserved {self._port.name} adapter name "
                        f"{NULL_ADAPTER!r}."
                    )
                found[ep.name] = _Registration(source=source, entry_point=ep)
            self._discovered = found
        return self._discovered
