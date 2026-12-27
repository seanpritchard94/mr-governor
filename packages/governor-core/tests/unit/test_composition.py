"""Configuration and the composition-root helper, through ``compose``."""

import os
from collections.abc import Iterable

import pytest

from governor_core.composition import Resolver, compose
from governor_core.config import AdapterSelection, GovernorSettings, unknown_variables
from governor_core.errors import (
    AdapterStartError,
    ConfigurationError,
    StartupError,
    UnknownAdapterError,
)
from governor_core.fail_mode import FailMode
from governor_core.registry import AdapterOptions, EntryPointLike, Port, Registry


class Monitor:
    def __init__(self, name: str) -> None:
        self.name = name


class Guard:
    def __init__(self, name: str) -> None:
        self.name = name


def no_entry_points(group: str) -> Iterable[EntryPointLike]:
    return []


def broken(options: AdapterOptions) -> Monitor:
    raise ConnectionError("down")


def broken_guard(options: AdapterOptions) -> Guard:
    raise ConnectionError("down")


def make_registries() -> tuple[Registry[Monitor], Registry[Guard]]:
    monitors = Registry(
        Port[Monitor](name="monitor", fail_mode=FailMode.OPEN, null=lambda: Monitor("null")),
        entry_points=no_entry_points,
    )
    monitors.register("phoenix", lambda options: Monitor(f"phoenix@{options['endpoint']}"))
    monitors.register("broken", broken)
    guards = Registry(
        Port[Guard](name="guard", fail_mode=FailMode.CLOSED), entry_points=no_entry_points
    )
    guards.register("rules", lambda options: Guard("rules"))
    guards.register("broken", broken_guard)
    return monitors, guards


class ServiceSettings(GovernorSettings):
    monitor: AdapterSelection = AdapterSelection(adapter="none")
    guard: AdapterSelection = AdapterSelection(adapter="rules")
    port: int = 8080


class Service:
    def __init__(self, monitor: Monitor, guard: Guard, port: int) -> None:
        self.monitor = monitor
        self.guard = guard
        self.port = port


def wire(settings: ServiceSettings, adapters: Resolver) -> Service:
    monitors, guards = make_registries()
    return Service(
        monitor=adapters.resolve(monitors, settings.monitor),
        guard=adapters.resolve(guards, settings.guard),
        port=settings.port,
    )


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.upper().startswith("GOVERNOR_"):
            monkeypatch.delenv(name)


def test_defaults() -> None:
    service, report = compose(ServiceSettings, wire)
    assert (service.monitor.name, service.guard.name, service.port) == ("null", "rules", 8080)
    assert [r.port for r in report.resolutions] == ["monitor", "guard"]
    assert report.degraded == ()


def test_environment_selects_adapters_and_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVERNOR_MONITOR__ADAPTER", "phoenix")
    monkeypatch.setenv("GOVERNOR_MONITOR__OPTIONS", '{"endpoint": "https://phoenix:6006"}')
    monkeypatch.setenv("GOVERNOR_PORT", "9000")
    service, _ = compose(ServiceSettings, wire)
    assert service.monitor.name == "phoenix@https://phoenix:6006"
    assert service.port == 9000


def test_whole_selection_as_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVERNOR_MONITOR", '{"adapter": "phoenix", "options": {"endpoint": "x"}}')
    service, _ = compose(ServiceSettings, wire)
    assert service.monitor.name == "phoenix@x"


def test_fail_open_fallback_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVERNOR_MONITOR__ADAPTER", "broken")
    service, report = compose(ServiceSettings, wire)
    assert service.monitor.name == "null"
    [degraded] = report.degraded
    assert (degraded.port, degraded.requested) == ("monitor", "broken")


def test_fail_closed_failure_stops_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVERNOR_GUARD__ADAPTER", "broken")
    with pytest.raises(AdapterStartError):
        compose(ServiceSettings, wire)


def test_unknown_adapter_stops_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVERNOR_MONITOR__ADAPTER", "phonix")
    with pytest.raises(UnknownAdapterError):
        compose(ServiceSettings, wire)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("GOVERNOR_MONITOR__ADAPTR", "phoenix"),  # nested typo: pydantic rejects it
        ("GOVERNOR_MONITR__ADAPTER", "phoenix"),  # top-level typo: unknown_variables
        ("GOVERNOR_PORT", "not-a-number"),
        ("GOVERNOR_MONITOR__ADAPTER", ""),
        ("GOVERNOR_MONITOR__OPTIONS", "{not json"),  # pydantic-settings SettingsError
    ],
)
def test_bad_configuration_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError):
        compose(ServiceSettings, wire)


def test_unknown_variables_ignores_other_prefixes_and_case() -> None:
    environ = {
        "GOVERNOR_PORT": "1",
        "governor_monitor__adapter": "x",
        "HOME": "/",
        "GOVERNOR_X": "",
    }
    assert unknown_variables(ServiceSettings, environ) == ["GOVERNOR_X"]


def test_settings_are_frozen() -> None:
    settings = ServiceSettings()
    with pytest.raises(ValueError, match="frozen"):
        settings.port = 1  # type: ignore[misc]  # the assignment is what is under test


def test_resolver_closes_after_wiring() -> None:
    kept: list[Resolver] = []

    def keep(settings: ServiceSettings, adapters: Resolver) -> None:
        kept.append(adapters)

    compose(ServiceSettings, keep)
    monitors, _ = make_registries()
    with pytest.raises(StartupError, match="only inside the composition root"):
        kept[0].resolve(monitors, AdapterSelection(adapter="none"))
