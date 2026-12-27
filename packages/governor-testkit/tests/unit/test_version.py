import tomllib
from importlib.metadata import requires
from pathlib import Path

import governor_testkit

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def test_version_matches_pyproject() -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert governor_testkit.__version__ == project["version"]


def test_depends_on_core() -> None:
    assert "governor-core" in (requires("governor-testkit") or [])
