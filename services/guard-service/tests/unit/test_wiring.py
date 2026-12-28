"""The composition root: chains from settings and fail-closed startup (the classifier guard's wiring is in ``test_decision_guard``)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from governor_core.composition import Resolver
from governor_core.config import AdapterSelection
from governor_core.errors import ConfigurationError, UnknownAdapterError
from governor_core.ports.guard import (
    GuardPoint,
)
from governor_guard_service.settings import (
    GuardLinkSettings,
    GuardServiceSettings,
)
from governor_guard_service.wiring import GuardContext, Registries, wire

PROJECT = Path(__file__).parents[2]
PROTO = PROJECT / "proto" / "ext_mcp.proto"
GENERATED = PROJECT / "src" / "governor_guard_service" / "_proto"


def link(adapter: str) -> GuardLinkSettings:
    return GuardLinkSettings(name="g", guard=AdapterSelection(adapter=adapter))


def test_an_unknown_guard_adapter_stops_startup() -> None:
    settings = GuardServiceSettings(chains={GuardPoint.INBOUND_CONTEXT: (link("no-such-guard"),)})
    with pytest.raises(UnknownAdapterError):
        wire(settings, Resolver(), Registries())


def test_an_empty_chain_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="empty"):
        wire(GuardServiceSettings(chains={GuardPoint.LLM_REQUEST: ()}), Resolver(), Registries())


def test_chains_are_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "GOVERNOR_CHAINS",
        '{"g1": [{"name": "rules", "guard": {"adapter": "x"}, "mode": "enforce"}]}',
    )
    settings = GuardServiceSettings()
    (only,) = settings.chains[GuardPoint.INBOUND_CONTEXT]
    assert (only.name, only.mode.value, only.timeout_seconds) == ("rules", "enforce", 1.0)


def test_a_guard_link_name_is_checked() -> None:
    with pytest.raises(ValueError, match="pattern"):
        GuardLinkSettings(name="Bad Name", guard=AdapterSelection(adapter="x"))


def test_a_guard_that_needs_decisions_fails_without_them() -> None:
    with pytest.raises(ConfigurationError, match="GOVERNOR_DECISIONS"):
        GuardContext(None).require_decisions("probe")


def test_the_generated_ext_mcp_module_is_current() -> None:
    pytest.importorskip("grpc_tools")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "in" / "governor_guard_service" / "_proto"
        source.mkdir(parents=True)
        (source / "ext_mcp.proto").write_bytes(PROTO.read_bytes())
        out = Path(tmp) / "out"
        out.mkdir()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "grpc_tools.protoc",
                f"-I{Path(tmp) / 'in'}",
                f"--python_out={out}",
                f"--pyi_out={out}",
                str(source / "ext_mcp.proto"),
            ],
            check=True,
            capture_output=True,
        )
        for name in ("ext_mcp_pb2.py", "ext_mcp_pb2.pyi"):
            generated = (out / "governor_guard_service" / "_proto" / name).read_text()
            assert generated == (GENERATED / name).read_text(), f"regenerate {name} (README)"
