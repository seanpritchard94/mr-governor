"""The adapter's options: the gateway URL and an optional model catalog file."""

from pathlib import Path

import pytest

from governor_core.errors import ConfigurationError
from governor_core.registry import AdapterOptionsError
from governor_llm_anthropic.loader import load


def test_the_loader_needs_a_gateway_url() -> None:
    with pytest.raises(AdapterOptionsError):
        load({})
    assert load({"base_url": "https://agentgateway:8443"}) is not None


def test_the_loader_reads_a_deployment_catalog(tmp_path: Path) -> None:
    path = tmp_path / "catalog.yaml"
    path.write_text(
        'as_of: "2026-01-01"\nsource: test\nmodels:\n'
        '  - {id: m1, provider: local, price: {input: "1", output: "2"}}\n',
        encoding="utf-8",
    )
    assert load({"base_url": "https://agentgateway:8443", "model_catalog": str(path)}) is not None


def test_an_unreadable_catalog_stops_start_up(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot read the model catalog"):
        load({"base_url": "https://agentgateway:8443", "model_catalog": str(tmp_path / "none")})
    bad = tmp_path / "bad.yaml"
    bad.write_text("models: [", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="not valid YAML"):
        load({"base_url": "https://agentgateway:8443", "model_catalog": str(bad)})
