"""Compile lifecycle.yaml into agentgateway configuration (spike S1, throwaway).

A preview of the 2.2 policy compiler:

- each role becomes an ``allow`` CEL rule in ``mcpAuthorization``, the
  ``catalog`` role a list-only rule, and the ``deny`` overlay a ``require``;
- tool-call budgets become ``localRateLimit`` entries keyed by ``jwt.sub``;
- each run gets its own MCP endpoint, ``/runs/<run_id>/mcp``, whose
  ``ds-tools`` target is that run's container and whose ``authorization``
  rule requires the token's ``run_id`` to match.

``uv run python compile_policy.py`` regenerates ``config/agentgateway.yaml``
with the endpoint for ``run-a`` only; run_spike.py registers ``run-b`` at
runtime through the admin API. ``config/variants/`` holds the two rejected
routing designs, generated from the same code.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

import tokens

HERE = Path(__file__).parent
QUALIFIED = 'mcp.tool.target + "/" + mcp.tool.name'
FOREVER = "8760h"  # a budget is per phase visit, so its bucket never refills in practice
JWKS_URL = "https://jwks:8443/jwks.json"
# Targets marked forward_token in the lifecycle receive the caller's token (memory validates
# it itself, arch 7.5); every other target gets no credentials.
FORWARD_TOKEN = {
    "transformations": {
        "request": {"set": {"authorization": '"Bearer " + jwt.rawToken.unredacted()'}}
    }
}


def _cel_list(items: list[str]) -> str:
    return json.dumps(items)


def compile_rules(lifecycle: dict[str, Any]) -> list[dict[str, str]]:
    rules: list[dict[str, str]] = []
    for name, role in lifecycle["roles"].items():
        if role.get("kind") == "catalog":
            # List every tool, call none.
            rules.append({"allow": f'jwt.role == "{name}" && mcp.methodName == "tools/list"'})
            continue
        rules.append(
            {"allow": f'jwt.role == "{name}" && ({QUALIFIED}) in {_cel_list(role["tools"])}'}
        )
    # The deny overlay only narrows (principle 2). `require` fails closed on an
    # evaluation error, where `deny` would fail open.
    rules.append({"require": f"!has(jwt.deny) || !(({QUALIFIED}) in jwt.deny)"})
    return rules


def compile_budgets(lifecycle: dict[str, Any]) -> list[dict[str, Any]]:
    exempt = _cel_list(lifecycle.get("job_status_tools", []))
    entries: list[dict[str, Any]] = []
    for name, role in lifecycle["roles"].items():
        budget = role.get("tool_call_budget")
        if budget is None:
            continue
        entries.append(
            {
                "condition": (
                    f'mcp.methodName == "tools/call" && jwt.role == "{name}" && !(({QUALIFIED}) in {exempt})'
                ),
                "type": "requests",
                "maxTokens": budget,
                "tokensPerFill": budget,
                "fillInterval": FOREVER,
                "key": "jwt.sub",
            }
        )
    return entries


def shared_targets(lifecycle: dict[str, Any]) -> list[dict[str, Any]]:
    """Targets that are not per run, served on every endpoint."""
    out: list[dict[str, Any]] = []
    for name, target in lifecycle["targets"].items():
        if target.get("per_run"):
            continue
        entry: dict[str, Any] = {"name": name, "mcp": {"host": f"http://{name}:8000/mcp"}}
        if target.get("forward_token"):
            entry["policies"] = copy.deepcopy(FORWARD_TOKEN)
        out.append(entry)
    return out


def run_targets(lifecycle: dict[str, Any], run_id: str) -> list[dict[str, Any]]:
    """The run's own containers (named <target>-<run_id> by the launcher), then the shared targets."""
    per_run = [
        {"name": name, "mcp": {"host": f"http://{name}-{run_id}:8000/mcp"}}
        for name, target in lifecycle["targets"].items()
        if target.get("per_run")
    ]
    return per_run + shared_targets(lifecycle)


def run_binding(run_id: str) -> dict[str, Any]:
    return {"rules": [{"require": f'jwt.run_id == "{run_id}"'}]}


def run_endpoint(lifecycle: dict[str, Any], run_id: str) -> dict[str, Any]:
    return {
        "path": f"/runs/{run_id}/mcp",
        "targets": run_targets(lifecycle, run_id),
        "policies": {"authorization": run_binding(run_id)},
    }


def compile_config(lifecycle: dict[str, Any], runs: list[str]) -> dict[str, Any]:
    return {
        "config": {
            "adminAddr": "0.0.0.0:15000",
            "logging": {"format": "json", "level": "info"},
        },
        "gateways": {"mcp": {"port": 3000}},
        "frontendPolicies": {
            "accessLog": {
                "add": {
                    "jwt_sub": "jwt.sub",
                    "jwt_jti": "jwt.jti",
                    "jwt_role": "jwt.role",
                    "jwt_run_id": "jwt.run_id",
                    "mcp_method": "mcp.methodName",
                    "mcp_tool": QUALIFIED,
                },
                "otlp": {"host": "otel-collector:4317", "protocol": "grpc"},
            },
        },
        "mcp": {
            "gateways": "mcp",
            "prefixMode": "always",
            "policies": {
                "jwtAuth": {
                    "mode": "strict",
                    "issuer": tokens.ISSUER,
                    "audiences": [tokens.AUDIENCE_MCP],
                    "jwks": {"url": JWKS_URL},
                },
                "mcpAuthorization": {"rules": compile_rules(lifecycle)},
                "localRateLimit": {"conditional": compile_budgets(lifecycle)},
            },
            # /mcp serves the long-lived targets only (for the engine's catalog checks).
            "targets": shared_targets(lifecycle),
            "endpoints": [run_endpoint(lifecycle, run) for run in runs],
        },
    }


def variant_dynamic_backend(lifecycle: dict[str, Any]) -> dict[str, Any]:
    """Rejected design 1: one endpoint, ds-tools dialled at a host built from jwt.run_id."""
    cfg = compile_config(lifecycle, runs=[])
    cfg["backends"] = [
        {"name": "ds-tools-for-run", "dynamic": {"target": '"ds-tools-" + jwt.run_id + ":8000"'}}
    ]
    cfg["mcp"]["targets"] = [
        {"name": "ds-tools", "mcp": {"backend": "ds-tools-for-run", "path": "/mcp"}}
    ]
    cfg["mcp"]["targets"] += shared_targets(lifecycle)
    return cfg


def variant_conditional_targets(lifecycle: dict[str, Any]) -> dict[str, Any]:
    """Rejected design 2: one endpoint, one ds-tools target per run, picked by a target condition."""
    cfg = compile_config(lifecycle, runs=[])
    cfg["mcp"]["targets"] = [
        {
            "name": "ds-tools",
            "condition": f'jwt.run_id == "{run}"',
            "mcp": {"host": f"http://ds-tools-{run}:8000/mcp"},
        }
        for run in ("run-a", "run-b")
    ] + shared_targets(lifecycle)
    return cfg


HEADER = (
    "# yaml-language-server: $schema=https://agentgateway.dev/schema/config\n"
    "# GENERATED by compile_policy.py from lifecycle.yaml. Do not edit by hand.\n"
)


def dump(cfg: dict[str, Any]) -> str:
    return HEADER + yaml.safe_dump(cfg, sort_keys=False, width=200)


def load_lifecycle() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((HERE / "lifecycle.yaml").read_text())
    return data


def main() -> None:
    lifecycle = load_lifecycle()
    (HERE / "config" / "variants").mkdir(parents=True, exist_ok=True)
    outputs = {
        "config/agentgateway.yaml": compile_config(lifecycle, runs=["run-a"]),
        "config/variants/dynamic-backend.yaml": variant_dynamic_backend(lifecycle),
        "config/variants/conditional-targets.yaml": variant_conditional_targets(lifecycle),
    }
    for rel, cfg in outputs.items():
        (HERE / rel).write_text(dump(cfg))
        print(f"wrote {rel}")


if __name__ == "__main__":
    main()
