"""Shared support for ds-tools' tests: a server over a small dataset, and a way to call it."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.server import build_server, load
from governor_ds_tools.settings import LaunchSettings
from governor_mcp_kit.server import KitServer


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


def classification_frame(rows: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=rows)
    x2 = rng.normal(size=rows)
    return pd.DataFrame(
        {
            "id": np.arange(rows),
            "x1": x1,
            "x2": x2,
            "site": rng.choice(["a", "b", "c"], size=rows),
            "color": rng.choice(["red", "green", "blue"], size=rows),
            "target": (x1 + 0.5 * x2 + rng.normal(scale=0.5, size=rows) > 0).astype(int),
        }
    )


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "data"
    directory.mkdir()
    classification_frame().to_csv(directory / "train.csv", index=False)
    pd.DataFrame({"site": ["a", "b", "c"], "size": [1, 2, 3]}).to_csv(
        directory / "sites.csv", index=False
    )
    pd.DataFrame({"id": [1], "target": [0]}).to_csv(
        directory / "sample_submission.csv", index=False
    )
    (directory / "README.md").write_text("Predict the target from x1 and x2.\n")
    return directory


@pytest.fixture
def settings(data_dir: Path, tmp_path: Path) -> LaunchSettings:
    return LaunchSettings(data_path=data_dir, results_dir=tmp_path / "results")


@pytest.fixture
def kit(settings: LaunchSettings) -> KitServer:
    server = build_server(settings)
    run(load(server, settings))
    return server
