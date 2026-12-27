from pathlib import Path

import pytest

from governor_core.lifecycle import EngineGrants, LifecycleSchema, load_lifecycle
from governor_core.policy import QualifiedTool, ToolCatalog

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def example_path() -> Path:
    return FIXTURES / "example_lifecycle.yaml"


@pytest.fixture
def example_schema(example_path: Path) -> LifecycleSchema:
    return load_lifecycle(example_path)


@pytest.fixture
def example_catalog() -> ToolCatalog:
    return ToolCatalog.of(
        [
            "notes/search",
            "notes/read",
            "notes/score",
            "notes/summarize",
            "notes/outline",
            "memory/recall_memory",
        ],
        engine_only=["memory/remember", "notes/seed_config", "notes/cancel_jobs"],
    )


@pytest.fixture
def example_grants() -> EngineGrants:
    return EngineGrants(
        control_plane=frozenset({QualifiedTool.parse("notes/cancel_jobs")}),
        declared=frozenset({QualifiedTool.parse("notes/seed_config")}),
    )
