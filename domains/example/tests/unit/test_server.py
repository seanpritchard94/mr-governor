"""The ``notes`` container's settings, read from the environment the launcher (1.9) sets."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from governor_core.ports.run_store import StoreTree
from governor_example.server import ContainerSettings, run_files


def _env(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> None:
    values = {
        "MRG_RUN_ID": "run-7",
        "MRG_TARGET": "notes",
        "MRG_LAUNCH_OPTIONS": json.dumps({"topic": "Tides", "facts": ["The moon pulls."]}),
        "MRG_RUN_STORE_ROOT": "/runstore",
        # The kit's own variables share the prefix and are not ours to refuse.
        "MRG_MCP_PORT": "8443",
    }
    for key, value in {**values, **overrides}.items():
        monkeypatch.setenv(key, value)


def test_the_launchers_environment_gives_the_subject(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch)
    container = ContainerSettings()
    assert container.run_id == "run-7"
    assert container.target == "notes"
    assert container.launch_options.topic == "Tides"
    assert container.launch_options.facts == ("The moon pulls.",)


def test_unknown_launch_options_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, MRG_LAUNCH_OPTIONS=json.dumps({"topic": "Tides", "data_path": "/x"}))
    with pytest.raises(ValidationError):
        ContainerSettings()


@pytest.mark.parametrize("run_id", ["../other-run", "a/b", ""])
def test_a_run_id_that_could_leave_the_run_store_is_refused(
    monkeypatch: pytest.MonkeyPatch, run_id: str
) -> None:
    _env(monkeypatch, MRG_RUN_ID=run_id)
    with pytest.raises(ValidationError):
        ContainerSettings()


def test_checkpoints_go_to_the_file_system_run_store_on_the_mounted_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The real composition path: the registry finds runstore-fs by entry point.
    _env(monkeypatch, MRG_RUN_STORE_ROOT=str(tmp_path))
    files = run_files(ContainerSettings())
    asyncio.run(files.write(StoreTree.CHECKPOINTS, "probe.bin", b"x"))
    assert (tmp_path / "checkpoints" / "run-7" / "probe.bin").read_bytes() == b"x"


def test_a_missing_run_store_root_stops_the_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from governor_core.errors import AdapterStartError

    _env(monkeypatch, MRG_RUN_STORE_ROOT=str(tmp_path / "absent"))
    with pytest.raises((AdapterStartError, NotADirectoryError)):
        run_files(ContainerSettings())
