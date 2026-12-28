"""infra/agentgateway/render-config.sh: the configuration the compose stack's gateway loads (plan 2.3).

The rendered file is what init writes into the gateway's volume, so each
check here is on what the gateway enforces: a token the engine signed on the
MCP listener, the domain's compiled policy beside it, both listeners bound to
the control address only (plan 2.5), the access log streamed to the engine,
no provider cookie passed to the worker, and the LLM listener's upstream:
the mock provider, or Anthropic for the live smoke test (plan 2.6).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

AGENTGATEWAY = Path(__file__).parents[1] / "agentgateway"
SCRIPT = AGENTGATEWAY / "render-config.sh"
TEMPLATE = AGENTGATEWAY / "config.yaml"
DOMAINS = ("example", "data-science")
IP = "10.231.0.10"
KEY = "ab" * 32

# Any: YAML documents, read key by key.
type Doc = dict[str, object]


UPSTREAMS = ("mock", "live")


def _models(upstream: str) -> Path:
    return AGENTGATEWAY / "models" / f"{upstream}.yaml"


def _render(
    policies: Path, ip: str = IP, key: str = KEY, models: Path | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["sh", str(SCRIPT), str(TEMPLATE), str(policies), ip, key, str(models or _models("mock"))],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _policies(domain: str) -> Path:
    return AGENTGATEWAY / "policy" / domain / "mcp-policies.yaml"


def _doc(domain: str, upstream: str = "mock") -> Doc:
    done = _render(_policies(domain), models=_models(upstream))
    assert done.returncode == 0, done.stderr
    assert "@" not in "".join(
        line for line in done.stdout.splitlines() if not line.lstrip().startswith("#")
    ), "a placeholder was left"
    loaded: Doc = yaml.safe_load(done.stdout)
    return loaded


@pytest.mark.parametrize("domain", DOMAINS)
def test_the_mcp_listener_checks_tokens_and_enforces_the_compiled_policy(domain: str) -> None:
    doc = _doc(domain)
    mcp = doc["mcp"]
    assert isinstance(mcp, dict)
    policies = mcp["policies"]
    compiled = yaml.safe_load(_policies(domain).read_text("utf-8"))
    assert policies == {
        "jwtAuth": {
            "mode": "strict",
            "issuer": "https://engine:8443",
            "audiences": ["mcp-gateway"],
            "jwks": {"url": "https://engine:8443/.well-known/jwks.json"},
        },
        **compiled,
    }
    assert set(compiled) == {"authorization", "mcpAuthorization", "localRateLimit"}
    assert mcp["prefixMode"] == "always"
    # A target that is down (memory-service) drops out of a run's endpoint
    # instead of failing it (plan 4.4); the policy suite runs the same setting.
    assert mcp["failureMode"] == "failOpen"


@pytest.mark.parametrize("domain", DOMAINS)
def test_every_listener_binds_to_the_control_address_only(domain: str) -> None:
    doc = _doc(domain)
    gateways = doc["gateways"]
    assert isinstance(gateways, dict) and gateways
    for name, listener in gateways.items():
        assert listener["bindAddress"] == IP, name
        assert listener["tls"]["cert"] == "/certs/self/tls.crt", name
    config = doc["config"]
    assert isinstance(config, dict)
    assert config["session"] == {"key": KEY}
    assert config["adminAddr"].startswith("unix:")
    for local in ("statsAddr", "readinessAddr"):
        assert config[local].startswith("127.0.0.1:"), local


def test_the_access_log_streams_to_the_engine_with_its_key() -> None:
    access = _doc("example")["frontendPolicies"]
    assert isinstance(access, dict)
    otlp = access["accessLog"]["otlp"]
    assert (otlp["host"], otlp["protocol"], otlp["path"]) == ("engine:8443", "http", "/v1/logs")
    assert otlp["policies"]["backendTLS"] == {"root": "/certs/ca/ca.crt"}
    assert otlp["policies"]["backendAuth"] == {
        "key": {"value": {"file": "/gateway-admin/access-log.key"}}
    }


@pytest.mark.parametrize("upstream", UPSTREAMS)
def test_the_llm_listener_drops_provider_cookies(upstream: str) -> None:
    llm = _doc("example", upstream)["llm"]
    assert isinstance(llm, dict)
    assert llm["policies"] == {"transformations": {"response": {"remove": ["set-cookie"]}}}


def test_the_mock_upstream_sends_both_protocols_to_the_mock() -> None:
    llm = _doc("example", "mock")["llm"]
    assert isinstance(llm, dict)
    models = {m["name"]: m for m in llm["models"]}
    assert set(models) == {"claude-*", "gpt-*"}
    for model in models.values():
        assert model["params"]["baseUrl"] == "https://mock-llm:8443/v1"
        assert model["backendTLS"] == {"root": "/certs/ca/ca.crt"}
    assert models["claude-*"]["params"]["apiKey"] == "$ANTHROPIC_API_KEY"
    assert models["gpt-*"]["params"]["apiKey"] == "$OPENAI_API_KEY"


def test_the_live_upstream_sends_claude_models_to_anthropic_with_the_gateways_key() -> None:
    """Plan 2.6: no baseUrl (Anthropic's own API), no private CA, and the key by
    reference to the gateway's environment, never a value in the file."""
    llm = _doc("example", "live")["llm"]
    assert isinstance(llm, dict)
    assert llm["models"] == [
        {"name": "claude-*", "provider": "anthropic", "params": {"apiKey": "$ANTHROPIC_API_KEY"}}
    ]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"ip": "10.0.0.1; rm -rf /"}, "not an IPv4 address"),
        ({"key": "not hex"}, "must be hex"),
        ({"policies": "missing"}, "no compiled policy"),
        ({"models": "missing"}, "no models file"),
    ],
)
def test_bad_inputs_are_refused(args: dict[str, str], message: str, tmp_path: Path) -> None:
    policies = tmp_path / "nope.yaml" if args.get("policies") else _policies("example")
    models = tmp_path / "nope.yaml" if args.get("models") else None
    done = _render(policies, ip=args.get("ip", IP), key=args.get("key", KEY), models=models)
    assert done.returncode != 0
    assert message in done.stderr
