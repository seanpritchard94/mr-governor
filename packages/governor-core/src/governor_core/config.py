"""Typed service configuration (pydantic-settings).

Each service declares one settings class, a subclass of
:class:`GovernorSettings`, with one :class:`AdapterSelection` field per port it
wires. Its composition root reads it once (see
:mod:`governor_core.composition`); nothing else reads the environment.

Environment variables use the ``GOVERNOR_`` prefix and ``__`` for nesting, so a
monitor selection is configured as::

    GOVERNOR_MONITOR__ADAPTER=phoenix
    GOVERNOR_MONITOR__OPTIONS='{"endpoint": "https://phoenix:6006"}'

A whole nested value may also be given as JSON
(``GOVERNOR_MONITOR='{"adapter": "phoenix"}'``). Names are case-insensitive,
and pydantic-settings lowercases keys read through ``__`` nesting, so give
options with case-sensitive keys as JSON.

pydantic-settings ignores a prefixed variable that matches no field, so a
typo in a top-level name would be silent. :func:`unknown_variables` finds
them, and :func:`governor_core.composition.compose` refuses to start when
there are any.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["ENV_PREFIX", "AdapterSelection", "GovernorSettings", "unknown_variables"]

ENV_PREFIX = "GOVERNOR_"


class AdapterSelection(BaseModel):
    """Which adapter a port uses, and that adapter's own options.

    The options stay untyped here because the core does not know any
    adapter; the adapter validates them with its own model
    (:func:`governor_core.registry.parse_options`).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter: str = Field(min_length=1)
    options: dict[str, JsonValue] = Field(default_factory=dict)


class GovernorSettings(BaseSettings):
    """Base class for a service's settings.

    Unknown fields are rejected, settings are immutable once read, and
    environment variable names are case-insensitive.
    """

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter="__",
        extra="forbid",
        frozen=True,
    )


def unknown_variables(
    settings_type: type[GovernorSettings], environ: Mapping[str, str]
) -> list[str]:
    """The ``GOVERNOR_`` variables in ``environ`` that name no field of ``settings_type``."""
    fields = {name.lower() for name in settings_type.model_fields}
    unknown = []
    for variable in environ:
        upper = variable.upper()
        if not upper.startswith(ENV_PREFIX):
            continue
        field = upper.removeprefix(ENV_PREFIX).split("__", 1)[0].lower()
        if field not in fields:
            unknown.append(variable)
    return sorted(unknown)
