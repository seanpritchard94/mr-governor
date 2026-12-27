import logging
import sys
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from governor_core.errors import (
    AdapterStartError,
    ConfigurationError,
    DuplicateAdapterError,
    UnknownAdapterError,
)
from governor_core.fail_mode import FailMode
from governor_core.registry import (
    NULL_ADAPTER,
    AdapterOptions,
    AdapterOptionsError,
    EntryPointLike,
    Port,
    Registry,
    parse_options,
)


class Greeter:
    def __init__(self, greeting: str = "hello") -> None:
        self.greeting = greeting


class NullGreeter(Greeter):
    def __init__(self) -> None:
        super().__init__("")


OPEN = Port[Greeter](name="greeter", fail_mode=FailMode.OPEN, null=NullGreeter)
CLOSED = Port[Greeter](name="guard", fail_mode=FailMode.CLOSED)


@dataclass
class FakeEntryPoint:
    name: str
    value: str
    target: object
    loads: int = field(default=0)

    def load(self) -> object:
        self.loads += 1
        if isinstance(self.target, BaseException):
            raise self.target
        return self.target


def source(*eps: FakeEntryPoint) -> Callable[[str], Iterable[EntryPointLike]]:
    def entry_points(group: str) -> Iterable[EntryPointLike]:
        return list(eps)

    return entry_points


def no_entry_points(group: str) -> Iterable[EntryPointLike]:
    return []


def broken(options: AdapterOptions) -> Greeter:
    raise ConnectionError("endpoint unreachable")


# ------------------------------------------------------------ ports


def test_entry_point_group_follows_port_name() -> None:
    assert OPEN.entry_point_group == "governor.greeter"


def test_fail_open_port_needs_a_null_object() -> None:
    with pytest.raises(ValueError, match="needs a null object"):
        Port[Greeter](name="memory", fail_mode=FailMode.OPEN)


def test_fail_closed_port_has_no_off_mode() -> None:
    with pytest.raises(ValueError, match="must not have a null object"):
        Port[Greeter](name="guard", fail_mode=FailMode.CLOSED, null=NullGreeter)


def test_port_name_is_checked() -> None:
    with pytest.raises(ValueError, match="must match"):
        Port[Greeter](name="Bad Name", fail_mode=FailMode.CLOSED)


# ------------------------------------------------------------ selection


@pytest.mark.parametrize("port", [OPEN, CLOSED], ids=["fail-open", "fail-closed"])
def test_unknown_name_is_a_startup_error_whatever_the_fail_mode(port: Port[Greeter]) -> None:
    registry = Registry(port, entry_points=no_entry_points)
    registry.register("real", lambda options: Greeter())
    with pytest.raises(UnknownAdapterError) as info:
        registry.create("reel")
    assert info.value.name == "reel"
    assert "real" in info.value.available
    assert isinstance(info.value, ConfigurationError)


def test_none_selects_the_null_object_of_a_fail_open_port() -> None:
    registry = Registry(OPEN, entry_points=no_entry_points)
    assert NULL_ADAPTER in registry.names()
    resolution = registry.resolve(NULL_ADAPTER)
    assert isinstance(resolution.instance, NullGreeter)
    assert not resolution.degraded


def test_a_fail_closed_port_has_no_none_adapter() -> None:
    registry = Registry(CLOSED, entry_points=no_entry_points)
    assert NULL_ADAPTER not in registry.names()
    with pytest.raises(UnknownAdapterError):
        registry.create(NULL_ADAPTER)


def test_options_reach_the_loader() -> None:
    registry = Registry(OPEN, entry_points=no_entry_points)
    registry.register("custom", lambda options: Greeter(str(options["greeting"])))
    assert registry.create("custom", {"greeting": "hi"}).greeting == "hi"


# ------------------------------------------------------------ failed starts


def test_fail_open_port_falls_back_to_its_null_object(caplog: pytest.LogCaptureFixture) -> None:
    registry = Registry(OPEN, entry_points=no_entry_points)
    registry.register("broken", broken)
    with caplog.at_level(logging.WARNING):
        resolution = registry.resolve("broken")
    assert isinstance(resolution.instance, NullGreeter)
    assert resolution.degraded
    assert isinstance(resolution.error, ConnectionError)
    assert "fails open" in caplog.text


def test_fail_closed_port_stops_the_run() -> None:
    registry = Registry(CLOSED, entry_points=no_entry_points)
    registry.register("broken", broken)
    with pytest.raises(AdapterStartError) as info:
        registry.create("broken")
    assert isinstance(info.value.__cause__, ConnectionError)
    assert (info.value.port, info.value.name) == ("guard", "broken")


class GreeterOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    greeting: str


def load_with_options(options: AdapterOptions) -> Greeter:
    return Greeter(parse_options(GreeterOptions, options).greeting)


@pytest.mark.parametrize("port", [OPEN, CLOSED], ids=["fail-open", "fail-closed"])
def test_bad_options_are_fatal_even_for_a_fail_open_port(port: Port[Greeter]) -> None:
    registry = Registry(port, entry_points=no_entry_points)
    registry.register("strict", load_with_options)
    with pytest.raises(AdapterOptionsError):
        registry.create("strict", {"greting": "typo"})
    assert registry.create("strict", {"greeting": "hi"}).greeting == "hi"


# ------------------------------------------------------------ entry points


def test_discovery_is_lazy() -> None:
    chosen = FakeEntryPoint("chosen", "pkg.chosen:load", lambda options: Greeter("chosen"))
    other = FakeEntryPoint("other", "pkg.other:load", ImportError("no vendor SDK"))
    registry = Registry(OPEN, entry_points=source(chosen, other))

    assert registry.names() == ["chosen", NULL_ADAPTER, "other"]
    assert (chosen.loads, other.loads) == (0, 0)

    assert registry.create("chosen").greeting == "chosen"
    assert (chosen.loads, other.loads) == (1, 0)


def test_entry_point_that_fails_to_import_is_a_failed_start() -> None:
    ep = FakeEntryPoint("vendor", "pkg.vendor:load", ImportError("no vendor SDK"))
    assert Registry(OPEN, entry_points=source(ep)).resolve("vendor").degraded
    with pytest.raises(AdapterStartError):
        Registry(CLOSED, entry_points=source(ep)).create("vendor")


def test_entry_point_that_is_not_callable_is_a_failed_start() -> None:
    ep = FakeEntryPoint("odd", "pkg.odd:VALUE", 42)
    with pytest.raises(AdapterStartError) as info:
        Registry(CLOSED, entry_points=source(ep)).create("odd")
    assert isinstance(info.value.__cause__, TypeError)


def test_two_entry_points_with_one_name_are_a_startup_error() -> None:
    a = FakeEntryPoint("same", "a:load", lambda options: Greeter())
    b = FakeEntryPoint("same", "b:load", lambda options: Greeter())
    with pytest.raises(DuplicateAdapterError):
        Registry(OPEN, entry_points=source(a, b)).names()


def test_the_same_entry_point_seen_twice_is_not_a_duplicate() -> None:
    a = FakeEntryPoint("same", "a:load", lambda options: Greeter())
    assert Registry(OPEN, entry_points=source(a, a)).names() == [NULL_ADAPTER, "same"]


def test_register_cannot_shadow_an_entry_point() -> None:
    ep = FakeEntryPoint("taken", "a:load", lambda options: Greeter())
    registry = Registry(OPEN, entry_points=source(ep))
    with pytest.raises(DuplicateAdapterError):
        registry.register("taken", lambda options: Greeter())


def test_register_twice_is_an_error() -> None:
    registry = Registry(OPEN, entry_points=no_entry_points)
    registry.register("once", lambda options: Greeter())
    with pytest.raises(DuplicateAdapterError):
        registry.register("once", lambda options: Greeter())


def test_none_is_reserved() -> None:
    registry = Registry(OPEN, entry_points=no_entry_points)
    with pytest.raises(ValueError, match="reserved"):
        registry.register(NULL_ADAPTER, lambda options: Greeter())
    ep = FakeEntryPoint(NULL_ADAPTER, "a:load", lambda options: Greeter())
    with pytest.raises(ConfigurationError, match="reserved"):
        Registry(OPEN, entry_points=source(ep)).names()


# ------------------------------------------------------------ the real path


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Install a distribution that publishes two adapters of port ``greeter``.

    ``light`` is importable. ``heavy`` imports a vendor SDK that is not
    installed. Discovery goes through importlib.metadata, as in production.
    """
    package = f"fake_adapters_{uuid.uuid4().hex}"
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("")
    (tmp_path / package / "light.py").write_text(
        "def load(options):\n    return ('light', dict(options))\n"
    )
    (tmp_path / package / "heavy.py").write_text(
        "import a_vendor_sdk_that_is_not_installed  # noqa: F401\n"
        "def load(options):\n    return 'heavy'\n"
    )
    dist = tmp_path / f"{package}-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(
        f"[governor.greeter]\nlight = {package}.light:load\nheavy = {package}.heavy:load\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    yield package
    for name in [m for m in sys.modules if m.startswith(package)]:
        del sys.modules[name]


def test_installed_entry_points_resolve_lazily(installed: str) -> None:
    registry: Registry[object] = Registry(
        Port[object](name="greeter", fail_mode=FailMode.OPEN, null=object)
    )
    assert registry.names() == ["heavy", "light", NULL_ADAPTER]
    assert not any(m.startswith(installed) for m in sys.modules)

    assert registry.create("light", {"a": 1}) == ("light", {"a": 1})
    assert f"{installed}.light" in sys.modules
    assert f"{installed}.heavy" not in sys.modules

    resolution = registry.resolve("heavy")
    assert resolution.degraded
    assert isinstance(resolution.error, ImportError)


def test_installed_adapter_that_fails_to_import_stops_a_fail_closed_port(installed: str) -> None:
    registry: Registry[object] = Registry(Port[object](name="greeter", fail_mode=FailMode.CLOSED))
    with pytest.raises(AdapterStartError) as info:
        registry.create("heavy")
    assert isinstance(info.value.__cause__, ImportError)
