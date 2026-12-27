"""Write spike S2's agentgateway config and model cost catalog (throwaway).

A preview of what the 2.2 policy compiler emits for the LLM listener:

- ``config/model-catalog.json``: the gateway's cost configuration, written
  from the toy ``CATALOG`` below the way the compiler will write it from the
  engine's model catalog (architecture 7.4). The gateway loads it with
  ``config.modelCatalog[].file`` and reloads it when the file changes.
- ``config/agentgateway.yaml``: the LLM listener (JWT, tier authorization by
  role, token limits and a USD budget per ``jwt.sub``, guardrail webhook, the
  decisions route) and an MCP listener with the MCP guardrail hook.

``uv run python make_config.py`` regenerates both.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

import tokens

HERE = Path(__file__).parent
JWKS_URL = "https://jwks:8443/jwks.json"
MOCK = "http://mock-llm:8000/v1"
NOT_A_KEY = "spike-not-a-real-key"

# Tier -> (provider model id, USD per million input tokens, per million output tokens, roles allowed).
TIERS: dict[str, tuple[str, str, str, list[str]]] = {
    "standard": (
        "gpt-mock-standard",
        "1.00",
        "2.00",
        ["ds.cleaning", "ds.modeling.classification"],
    ),
    "reasoning": ("gpt-mock-reasoning", "3.00", "6.00", ["ds.modeling.classification"]),
}
# Token limit per visit (jwt.sub). The mock reports 1500 tokens a call.
TOKENS_PER_VISIT = 4000
# The USD budget per visit lives in the mock rate limit service (USD_BUDGET_MICROS).
JEV_RATES = ("0.042", "0")
# Tools marked risky in the lifecycle, as target/tool like the roles: the MCP guardrail hook checks
# their calls (architecture 7.6, G4).
RISKY_TOOLS = ["ds-tools/drop_table"]
QUALIFIED = 'mcp.tool.target + "/" + mcp.tool.name'


def catalog() -> dict[str, Any]:
    openai_models = {
        model: {"rates": {"input": inp, "output": out}} for model, inp, out, _ in TIERS.values()
    }
    return {
        "providers": {
            "openai": {"models": openai_models},
            "typesafe": {
                "models": {"jev-latest": {"rates": {"input": JEV_RATES[0], "output": JEV_RATES[1]}}}
            },
        }
    }


def _webhook() -> dict[str, Any]:
    # The guard service gets the visit's sub and role as headers, so it can match registered
    # instruction sections (architecture 7.6, provenance).
    return {
        "webhook": {
            "target": {"host": "guard-webhook:8000"},
            "headers": {"x-mrg-sub": "jwt.sub", "x-mrg-role": "jwt.role"},
        }
    }


def _jwt(audience: str) -> dict[str, Any]:
    return {
        "mode": "strict",
        "issuer": tokens.ISSUER,
        "audiences": [audience],
        "jwks": {"url": JWKS_URL},
    }


def config() -> dict[str, Any]:
    models: list[dict[str, Any]] = [
        {
            "name": tier,
            "provider": "openai",
            "params": {"baseUrl": MOCK, "apiKey": NOT_A_KEY, "model": model},
            "authorization": {"rules": [{"allow": f"jwt.role in {json.dumps(roles)}"}]},
            "guardrails": {"request": [_webhook()], "response": [_webhook()]},
        }
        for tier, (model, _inp, _out, roles) in TIERS.items()
    ]
    models.append(
        {
            "name": "jev-latest",
            "provider": "typesafe",
            "params": {"baseUrl": MOCK, "apiKey": NOT_A_KEY},
        }
    )
    models.append(
        {
            "name": "decisions-openai",
            "provider": "openai",
            "params": {"baseUrl": MOCK, "apiKey": NOT_A_KEY},
        }
    )
    return {
        "config": {
            "adminAddr": "0.0.0.0:15000",
            "logging": {"format": "json", "level": "info"},
            "modelCatalog": [{"file": "/gateway/model-catalog.json"}],
        },
        "gateways": {"llm": {"port": 4000}, "mcp": {"port": 3000}},
        "frontendPolicies": {
            "accessLog": {
                "add": {
                    "jwt_sub": "jwt.sub",
                    "jwt_role": "jwt.role",
                    "llm_input_tokens": "llm.inputTokens",
                    "llm_output_tokens": "llm.outputTokens",
                    "llm_cost_usd": "llm.cost.total",
                },
                "otlp": {"host": "otel-collector:4317", "protocol": "grpc"},
            },
            "tracing": {
                "host": "otel-collector:4317",
                "protocol": "grpc",
                "randomSampling": "true",
            },
        },
        "llm": {
            "gateways": "llm",
            "policies": {
                "jwtAuth": _jwt(tokens.AUDIENCE_LLM),
                "localRateLimit": [
                    {
                        "type": "tokens",
                        "maxTokens": TOKENS_PER_VISIT,
                        "tokensPerFill": TOKENS_PER_VISIT,
                        "fillInterval": "8760h",
                        "key": "jwt.sub",
                    }
                ],
                # A USD budget per visit: the cost of each call, in micro-dollars, charged to the
                # sub's descriptor once the response is known.
                "remoteRateLimit": {
                    "host": "guard-grpc:9000",
                    "domain": "mrg-llm-budget",
                    "descriptors": [
                        {
                            "entries": [{"key": "sub", "value": "jwt.sub"}],
                            "type": "tokens",
                            "cost": "int(llm.cost.total * 1000000.0)",
                        }
                    ],
                },
            },
            "models": models,
        },
        "mcp": {
            "gateways": "mcp",
            "policies": {
                "jwtAuth": _jwt(tokens.AUDIENCE_MCP),
                "mcpGuardrails": {
                    "processors": [
                        {
                            "kind": "remote",
                            "methods": {"tools/call": "request", "tools/list": "response"},
                            "host": "guard-grpc:9000",
                            # The hook has no condition of its own, so every matching call reaches the
                            # guard. The compiler can pass the risky-tool decision along as metadata.
                            "metadata": {
                                "sub": "jwt.sub",
                                "role": "jwt.role",
                                "risky": f"{QUALIFIED} in {json.dumps(RISKY_TOOLS)}",
                            },
                            "failureMode": "failClosed",
                        }
                    ]
                },
            },
            "targets": [{"name": "ds-tools", "mcp": {"host": "http://ds-tools:8000/mcp"}}],
        },
    }


HEADER = (
    "# yaml-language-server: $schema=https://agentgateway.dev/schema/config\n"
    "# GENERATED by make_config.py. Do not edit by hand.\n"
)


def main() -> None:
    (HERE / "config").mkdir(exist_ok=True)
    (HERE / "config" / "agentgateway.yaml").write_text(
        HEADER + yaml.safe_dump(config(), sort_keys=False, width=200)
    )
    (HERE / "config" / "model-catalog.json").write_text(json.dumps(catalog(), indent=2) + "\n")
    print("wrote config/agentgateway.yaml and config/model-catalog.json")


if __name__ == "__main__":
    main()
