"""infra/agentgateway/render-config.sh: the configuration the compose stack's gateway loads (plan 2.3).

The rendered file is what init writes into the gateway's volume, so each
check here is on what the gateway enforces: a token the engine signed on the
MCP listener, the domain's compiled policy beside it, the MCP and LLM
listeners bound to the control address only (plan 2.5) and each decision
listener to the address of the one network it serves, the access log streamed to the engine,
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
GUARD_IP = "10.231.1.10"
MEMORY_IP = "10.231.2.10"
KEY = "ab" * 32

# Any: YAML documents, read key by key.
type Doc = dict[str, object]


UPSTREAMS = ("mock", "live")


def _models(upstream: str) -> Path:
    return AGENTGATEWAY / "models" / f"{upstream}.yaml"


def _render(
    policies: Path,
    ip: str = IP,
    key: str = KEY,
    models: Path | None = None,
    llm_policies: Path | None = None,
    guard_ip: str = GUARD_IP,
    memory_ip: str = MEMORY_IP,
) -> subprocess.CompletedProcess[str]:
    llm = llm_policies or policies.with_name("llm-policies.yaml")
    return subprocess.run(
        [
            "sh",
            str(SCRIPT),
            str(TEMPLATE),
            str(policies),
            ip,
            key,
            str(models or _models("mock")),
            str(llm),
            guard_ip,
            memory_ip,
        ],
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
        "mcpGuardrails": GUARD_HOOK,
        **compiled,
    }
    assert set(compiled) == {"authorization", "mcpAuthorization", "localRateLimit"}
    assert mcp["prefixMode"] == "always"
    # A target that is down (memory-service) drops out of a run's endpoint
    # instead of failing it (plan 4.4); the policy suite runs the same setting.
    assert mcp["failureMode"] == "failOpen"


GUARD_HOOK = {
    "processors": [
        {
            "kind": "remote",
            "host": "guard-service:9443",
            "policies": {"backendTLS": {"root": "/certs/ca/ca.crt"}},
            "methods": {"tools/call": "full", "tools/list": "response"},
            "metadata": {"sub": "jwt.sub", "risky": "false"},
            "failureMode": "failClosed",
        }
    ]
}
"""guard-service's MCP hook (plan 6.4): every call both ways, every listing, failing closed."""


@pytest.mark.parametrize("domain", DOMAINS)
def test_each_listener_binds_to_its_own_fixed_address_only(domain: str) -> None:
    """The MCP and LLM listeners on the control address; the decisions listener (plan
    6.4) on the guard address alone and the memory-decisions listener (plan 5.6) on
    the memory address alone, both serving the same LLM routes and policies and
    neither the MCP routes."""
    doc = _doc(domain)
    gateways = doc["gateways"]
    assert isinstance(gateways, dict) and gateways
    binds = {"mcp": IP, "llm": IP, "decisions": GUARD_IP, "memory-decisions": MEMORY_IP}
    assert set(gateways) == set(binds)
    for name, listener in gateways.items():
        assert listener["bindAddress"] == binds[name], name
        assert listener["tls"]["cert"] == "/certs/self/tls.crt", name
    assert gateways["memory-decisions"]["port"] == 6443
    llm = doc["llm"]
    assert isinstance(llm, dict) and llm["gateways"] == ["llm", "decisions", "memory-decisions"]
    mcp = doc["mcp"]
    assert isinstance(mcp, dict) and mcp["gateways"] == "mcp"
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
    assert llm["policies"]["transformations"] == {"response": {"remove": ["set-cookie"]}}


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("upstream", UPSTREAMS)
def test_the_llm_listener_checks_tokens_and_the_compiled_llm_policy(
    domain: str, upstream: str
) -> None:
    """Plan 3.3: the engine's tokens for the llm-gateway audience, then the
    domain's compiled LLM policy (the models claim, the per-visit limit)."""
    llm = _doc(domain, upstream)["llm"]
    assert isinstance(llm, dict)
    policies = llm["policies"]
    assert policies["jwtAuth"] == {
        "mode": "strict",
        "issuer": "https://engine:8443",
        "audiences": ["llm-gateway"],
        "jwks": {"url": "https://engine:8443/.well-known/jwks.json"},
    }
    compiled = yaml.safe_load(
        (AGENTGATEWAY / "policy" / domain / "llm-policies.yaml").read_text("utf-8")
    )
    for name, value in compiled.items():
        assert policies[name] == value
    assert policies["authorization"]["rules"][0]["require"].startswith("has(jwt.models)")


def test_the_gateway_prices_calls_from_the_compiled_cost_catalog() -> None:
    config = _doc("example")["config"]
    assert isinstance(config, dict)
    assert config["modelCatalog"] == [{"file": "/gateway/model-catalog.json"}]


_WEBHOOK = {
    "webhook": {
        "target": {
            "host": "guard-service:8443",
            "policies": {"backendTLS": {"root": "/certs/ca/ca.crt"}},
        },
        "headers": {"x-mrg-sub": "jwt.sub"},
    }
}
GUARD_WEBHOOK = {"request": [_WEBHOOK], "response": [_WEBHOOK]}
"""guard-service's webhook (plan 6.4) on every model the worker calls, with sub from the token."""


def test_the_mock_upstream_sends_both_protocols_to_the_mock() -> None:
    llm = _doc("example", "mock")["llm"]
    assert isinstance(llm, dict)
    models = {m["name"]: m for m in llm["models"]}
    assert set(models) == {"claude-*", "anthropic/*"}
    for model in models.values():
        assert model["params"]["baseUrl"] == "https://mock-llm:8443/v1"
        assert model["backendTLS"] == {"root": "/certs/ca/ca.crt"}
        assert model["guardrails"] == GUARD_WEBHOOK
    assert models["claude-*"]["params"]["apiKey"] == "$ANTHROPIC_API_KEY"
    assert models["anthropic/*"]["params"]["apiKey"] == "$OPENAI_API_KEY"


def test_the_live_upstream_sends_claude_models_to_anthropic_with_the_gateways_key() -> None:
    """Plan 2.6: no baseUrl (Anthropic's own API), no private CA, and the key by
    reference to the gateway's environment, never a value in the file."""
    llm = _doc("example", "live")["llm"]
    assert isinstance(llm, dict)
    assert llm["models"] == [
        {
            "name": "claude-*",
            "provider": "anthropic",
            "params": {"apiKey": "$ANTHROPIC_API_KEY"},
            "guardrails": GUARD_WEBHOOK,
        },
        {
            "name": "anthropic/*",
            "provider": "openai",
            "params": {"baseUrl": "https://openrouter.ai/api/v1", "apiKey": "$OPENROUTER_API_KEY"},
            "guardrails": GUARD_WEBHOOK,
        },
        # No guardrails on the decision model: guard-service asks it, and
        # would otherwise screen its own questions.
        {"name": "jev-1.16.0", "provider": "typesafe", "params": {"apiKey": "$TYPESAFE_API_KEY"}},
    ]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"ip": "10.0.0.1; rm -rf /"}, "not an IPv4 address"),
        ({"guard_ip": "10.0.0.1 x"}, "not an IPv4 address"),
        ({"guard_ip": IP}, "must differ"),
        ({"memory_ip": "10.0.0.1/24"}, "not an IPv4 address"),
        ({"memory_ip": IP}, "must differ"),
        ({"memory_ip": GUARD_IP}, "must differ"),
        ({"key": "not hex"}, "must be hex"),
        ({"policies": "missing"}, "no compiled policy"),
        ({"models": "missing"}, "no models file"),
        ({"llm_policies": "missing"}, "no compiled LLM policy"),
    ],
)
def test_bad_inputs_are_refused(args: dict[str, str], message: str, tmp_path: Path) -> None:
    policies = tmp_path / "nope.yaml" if args.get("policies") else _policies("example")
    models = tmp_path / "nope.yaml" if args.get("models") else None
    llm = tmp_path / "nope-llm.yaml" if args.get("llm_policies") else None
    done = _render(
        policies,
        ip=args.get("ip", IP),
        key=args.get("key", KEY),
        models=models,
        llm_policies=llm,
        guard_ip=args.get("guard_ip", GUARD_IP),
        memory_ip=args.get("memory_ip", MEMORY_IP),
    )
    assert done.returncode != 0
    assert message in done.stderr
