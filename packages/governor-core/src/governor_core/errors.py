"""Typed startup errors.

Every error here is raised while a service builds its composition root, before
any paid call. Callers match on the class, never on the message.
"""


class StartupError(Exception):
    """The service cannot start: configuration or wiring is wrong."""


class ConfigurationError(StartupError):
    """Configuration names something that does not exist or is inconsistent."""


class UnknownAdapterError(ConfigurationError):
    """Configuration selects an adapter name that no registration provides.

    This is always fatal, whatever the port's fail mode: a typo must never
    silently turn a port off.
    """

    def __init__(self, port: str, name: str, available: list[str]) -> None:
        self.port = port
        self.name = name
        self.available = available
        listed = ", ".join(available) if available else "none registered"
        super().__init__(f"Unknown {port} adapter {name!r}. Available: {listed}.")


class DuplicateAdapterError(ConfigurationError):
    """Two registrations (explicit or entry points) claim the same adapter name."""

    def __init__(self, port: str, name: str, sources: list[str]) -> None:
        self.port = port
        self.name = name
        self.sources = sources
        super().__init__(
            f"{port} adapter {name!r} is registered more than once: {', '.join(sources)}."
        )


class AdapterStartError(StartupError):
    """A known adapter of a fail-closed port failed to load or start.

    The original exception is chained as ``__cause__``.
    """

    def __init__(self, port: str, name: str) -> None:
        self.port = port
        self.name = name
        super().__init__(
            f"{port} adapter {name!r} failed to start, and the {port} port fails "
            "closed, so the run stops."
        )
