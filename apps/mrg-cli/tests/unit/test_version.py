import tomllib
from pathlib import Path

import governor_mrg_cli

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def test_version_matches_pyproject() -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert governor_mrg_cli.__version__ == project["version"]
