"""The composition root: settings from ``GOVERNOR_`` variables, adapters from entry points."""

import json

import pytest
from starlette.applications import Starlette

from governor_agent_worker.settings import AgentWorkerSettings
from governor_agent_worker.wiring import wire
from governor_core.composition import compose
from governor_core.errors import ConfigurationError
from governor_core.model_bridge import BridgeModelClient
from governor_core.ports.model import MODEL_PORT
from governor_core.registry import Registry

GATEWAY_MODEL = '{"adapter": "anthropic", "options": {"base_url": "https://agentgateway:8443"}}'


def test_the_worker_composes_from_its_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVERNOR_MODEL", GATEWAY_MODEL)
    monkeypatch.setenv("GOVERNOR_TLS__CERTFILE", "/run/tls/worker.crt")
    monkeypatch.setenv("GOVERNOR_TLS__KEYFILE", "/run/tls/worker.key")
    (app, settings), report = compose(AgentWorkerSettings, wire)
    assert isinstance(app, Starlette)
    assert settings.tls is not None and settings.tls.certfile == "/run/tls/worker.crt"
    assert report.degraded == ()


def test_the_worker_needs_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOVERNOR_MODEL", raising=False)
    with pytest.raises(ConfigurationError):
        compose(AgentWorkerSettings, wire)


def test_an_unknown_variable_is_a_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVERNOR_MODEL", GATEWAY_MODEL)
    monkeypatch.setenv("GOVERNOR_ANTHROPIC_API_KEY", "not-a-setting")
    with pytest.raises(ConfigurationError, match="GOVERNOR_ANTHROPIC_API_KEY"):
        compose(AgentWorkerSettings, wire)


@pytest.mark.parametrize(
    ("adapter", "url"),
    [
        ("anthropic", "https://agentgateway:4443/v1/messages"),
        ("openai", "https://agentgateway:4443/v1/chat/completions"),
    ],
)
def test_the_wire_protocol_is_chosen_by_configuration_alone(
    monkeypatch: pytest.MonkeyPatch, adapter: str, url: str
) -> None:
    # Plan 3.1: switching protocol (and so provider) is a GOVERNOR_MODEL change.
    options = {"base_url": "https://agentgateway:4443"}
    monkeypatch.setenv("GOVERNOR_MODEL", json.dumps({"adapter": adapter, "options": options}))
    _, report = compose(AgentWorkerSettings, wire)
    assert report.degraded == ()
    model = Registry(MODEL_PORT).create(adapter, dict(options))
    assert isinstance(model, BridgeModelClient)
    assert model.url == url
