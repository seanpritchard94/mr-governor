import tomllib
from pathlib import Path

import governor_monitor_phoenix

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def test_version_matches_pyproject() -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert governor_monitor_phoenix.__version__ == project["version"]
