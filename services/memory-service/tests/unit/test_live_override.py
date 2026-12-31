"""The live stack's triage setting (plan 5.6, record 0048), read from ``infra/compose/live.override.yaml``.

These break when the override's triage, its token file or the engine's token
for memory-service stop agreeing, which otherwise only a paid live run shows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from governor_decisions_api.loader import DecisionsApiOptions
from governor_memory_service.triage import TriageSettings

OVERRIDE = Path(__file__).parents[4] / "infra" / "compose" / "live.override.yaml"

# Any: the compose file, read key by key.
type Doc = dict[str, Any]


def _services() -> Doc:
    loaded: Doc = yaml.safe_load(OVERRIDE.read_text("utf-8"))
    services: Doc = loaded["services"]
    return services


def _mount(service: Doc, target: str) -> Doc:
    (mount,) = [m for m in service["volumes"] if isinstance(m, dict) and m["target"] == target]
    return mount


def test_live_triage_is_advisory_on_jev_through_the_memory_decisions_listener() -> None:
    memory = _services()["memory-service"]
    triage = TriageSettings.model_validate_json(memory["environment"]["GOVERNOR_TRIAGE"])
    assert triage.mode == "advisory"
    assert triage.escalation is None
    (source,) = triage.sources
    assert source.model == "jev-1.16.0"
    assert source.client.adapter == "decisions-api"
    options = DecisionsApiOptions.model_validate(source.client.options)
    assert str(options.base_url).rstrip("/") == "https://agentgateway:6443"
    assert options.token_file == "/memory-decision-token/token"


def test_the_engine_writes_the_token_memory_service_reads() -> None:
    services = _services()
    callers = json.loads(services["engine"]["environment"]["GOVERNOR_DECISION_TOKENS"])
    (mine,) = [c for c in callers if c.get("caller") == "memory-service"]
    assert mine["models"] == ["jev-1.16.0"]
    assert mine["path"] == "/memory-decision-token/token"
    assert "memory-decision-token:/memory-decision-token" in services["engine"]["volumes"]
    mount = _mount(services["memory-service"], "/memory-decision-token")
    assert (mount["source"], mount["read_only"]) == ("memory-decision-token", True)
    # guard-service's token stays on its own volume: neither caller reads the other's.
    guard = _mount(services["guard-service"], "/decision-token")
    assert guard["source"] == "decision-token"
    assert not any(
        isinstance(m, dict) and m["source"] == "decision-token"
        for m in services["memory-service"]["volumes"]
    )
