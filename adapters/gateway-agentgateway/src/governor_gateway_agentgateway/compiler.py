"""The policy compiler: lifecycle roles and budgets to agentgateway v1.8.1 policy (plan 2.2).

The output is two files. :data:`POLICIES_FILE` is the authorization part of
the MCP listener's ``mcp.policies`` block, in the schema spike S1 confirmed
(decision records 0001 and 0014). Deployment (2.3) adds ``jwtAuth`` beside it,
because the issuer, audience and JWKS location are deployment settings, not
policy. It holds:

- ``authorization``: the **run binding**. A token reaches only its own run's
  endpoint, ``/runs/<run_id>/mcp``, because the request path must be the one
  its ``run_id`` claim names; only the ``catalog`` role and the domain's
  engine roles may also use the shared endpoint, ``/mcp``, which serves only
  the long-lived targets (memory-service, where the engine's outbox delivers
  after a run's endpoint is gone, plan 4.3). The rule is static, so it binds every endpoint
  the launcher registers from the moment it exists, and a rule an endpoint
  adds can only narrow it (both must hold). Anything else, a missing
  ``run_id`` included, gets HTTP 403.
- ``mcpAuthorization``: one ``allow`` rule per role, agent and engine roles
  alike, naming its qualified tools (so ``tools/list`` shows each role its own
  tools only); the ``catalog`` role's rule, which lists every tool and calls
  none; and the ``deny`` overlay as a ``require`` rule, which fails closed on
  an evaluation error where a ``deny`` rule would fail open. An unknown role
  matches no ``allow`` rule and holds nothing.
- ``localRateLimit``: one entry per role with a ``tool_calls`` budget, keyed
  by the token's ``sub`` (one phase visit), never refilling, and not counting
  job-status calls. Spike S1 found that every configuration reload resets
  these buckets, so they are a speed bump; the engine's refresh check against
  ``CallLog`` stays the binding control.

From plan 3.3 it also writes :data:`LLM_POLICIES_FILE`, the LLM listener's
part of ``llm.policies`` (decision record 0024):

- ``authorization``: a model call needs a token whose ``models`` claim names
  the requested model. The engine puts in a phase token the one model its
  phase's tier binds in that run (run configuration, which the engine alone
  decides), so a role reaches only its own tier's model, and a token minted
  without the claim reaches none.
- ``localRateLimit``: model calls per phase visit, keyed by the token's
  ``sub``, never refilling, at the loosest ``turns`` budget of any agent
  role (agentgateway v1.8.1's LLM limits take no condition, so one limit
  covers every role). Only phase tokens are limited this way: a token of any
  other subject (a decision caller's) is keyed by its ``jti``. Like the MCP
  limits, a reload resets it; the engine's refresh check against
  ``CallLog``, which now holds the model calls and their metered cost, stays
  the binding control.

:data:`GUARDRAILS_FILE` is the policy part of the MCP listener's
``mcpGuardrails`` remote processor (plan 6.7, decision records 0002 and
0047): the methods it sees, ``failClosed``, and the ``metadata`` the gateway
evaluates for each call and sends guard-service: ``sub`` (``jwt.sub``),
``tool`` (the qualified name, which G4 screens and its calibration set uses)
and ``risky``, true exactly for the tools the domain marks. Deployment (6.4)
adds ``kind``, ``host`` and ``backendTLS``, which name where guard-service
runs. guard-service counts a call whose ``risky`` key is missing as risky,
because the gateway drops a key whose expression fails.

Compilation is pure and deterministic: roles and tools are sorted, and the
same policy always gives the same bytes, so CI can check the checked-in file
is current (``mrg policy compile --check``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import yaml

from governor_core.lifecycle.schema import Budgets
from governor_core.policy.model import CATALOG_ROLE, PolicyModel, RoleKind
from governor_core.ports.policy_compiler import CompiledPolicy
from governor_gateway_agentgateway import cel
from governor_mcp_kit.protocol import JOB_STATUS_TOOL

__all__ = [
    "GUARDRAILS_FILE",
    "LLM_POLICIES_FILE",
    "MAX_BUDGET_ENTRIES",
    "NEVER_REFILL",
    "POLICIES_FILE",
    "RUN_ENDPOINT_PREFIX",
    "RUN_ENDPOINT_SUFFIX",
    "SHARED_ENDPOINT",
    "AgentgatewayPolicyCompiler",
    "PolicyCompileError",
    "guardrail_processor",
    "run_binding",
]

POLICIES_FILE = "mcp-policies.yaml"
GUARDRAILS_FILE = "mcp-guardrails.yaml"
LLM_POLICIES_FILE = "llm-policies.yaml"

MODELS_CLAIM_RULE = "has(jwt.models) && llm.requestModel in jwt.models"
"""A model call needs a token that names its model (decision record 0024)."""

PHASE_VISIT_KEY = 'jwt.sub.matches("/phase-[0-9]+$") ? jwt.sub : jwt.jti'
"""The model-call limit's bucket: one per phase visit; any other caller's per token.

agentgateway shares one bucket among requests whose key cannot be evaluated,
so the expression always evaluates for a verified token.
"""

RUN_ENDPOINT_PREFIX = "/runs/"
RUN_ENDPOINT_SUFFIX = "/mcp"
"""A run's endpoint is ``/runs/<run_id>/mcp``, as the launcher registers it (decision record 0001)."""

SHARED_ENDPOINT = "/mcp"
"""The endpoint of the long-lived targets: the catalog token (architecture 6.6) and engine roles (plan 4.3)."""

NEVER_REFILL = "8760h"
"""A budget is per phase visit, and a visit's token lives minutes, so its bucket never refills."""

MAX_BUDGET_ENTRIES = 64
"""agentgateway v1.8.1 accepts at most 64 conditional rate-limit entries (decision record 0001)."""

HEADER = """\
# yaml-language-server: $schema=https://agentgateway.dev/schema/config
# GENERATED by `mrg policy compile` (adapters/gateway-agentgateway). Do not edit by hand.
#
# The authorization policies of agentgateway v1.8.1's MCP listener, compiled
# from the domain's lifecycle (decision record 0014). They go under
# `mcp.policies`, beside the deployment's `jwtAuth`.
"""

LLM_HEADER = """\
# yaml-language-server: $schema=https://agentgateway.dev/schema/config
# GENERATED by `mrg policy compile` (adapters/gateway-agentgateway). Do not edit by hand.
#
# The authorization and limits of agentgateway v1.8.1's LLM listener, compiled
# from the domain's lifecycle (decision record 0024). They go under
# `llm.policies`, beside the deployment's `jwtAuth`.
"""


GUARDRAILS_HEADER = """\
# GENERATED by `mrg policy compile` (adapters/gateway-agentgateway). Do not edit by hand.
#
# The policy part of agentgateway v1.8.1's `mcpGuardrails` remote processor,
# compiled from the domain's risky-tool marks (plan 6.7, decision record
# 0047). Deployment adds `kind: remote`, `host` and `policies.backendTLS`.
"""

GUARDED_METHODS = {"tools/call": "full"}
"""The hook sees every call's request and result (G2, G4, G1; record 0033)."""


class PolicyCompileError(ValueError):
    """The policy cannot be expressed in this gateway's configuration."""


class AgentgatewayPolicyCompiler:
    """Compiles a :class:`PolicyModel` into agentgateway policy.

    ``job_status_tools`` are the tool names (on any target) that budgets do not
    count: the MCP kit's ``get_job_status`` by default (architecture 7.1).
    """

    def __init__(self, *, job_status_tools: Iterable[str] = (JOB_STATUS_TOOL,)) -> None:
        self._job_status_tools = tuple(sorted(set(job_status_tools)))

    def compile(self, policy: PolicyModel, budgets: Mapping[str, Budgets]) -> CompiledPolicy:
        unknown = sorted(set(budgets) - policy.role_names())
        if unknown:
            raise PolicyCompileError(f"budgets name roles the policy does not hold: {unknown}")
        policies: dict[str, Any] = {
            "authorization": {"rules": [{"require": run_binding(_engine_roles(policy))}]},
            "mcpAuthorization": {"rules": self._tool_rules(policy)},
        }
        limits = self._budget_entries(budgets)
        if limits:
            policies["localRateLimit"] = {"conditional": limits}
        llm = self._llm_policies(policy, budgets)
        return CompiledPolicy(
            files={
                POLICIES_FILE: HEADER + _dump(policies),
                LLM_POLICIES_FILE: LLM_HEADER + _dump(llm),
                GUARDRAILS_FILE: GUARDRAILS_HEADER + _dump(guardrail_processor(policy)),
            }
        )

    def _llm_policies(self, policy: PolicyModel, budgets: Mapping[str, Budgets]) -> dict[str, Any]:
        policies: dict[str, Any] = {"authorization": {"rules": [{"require": MODELS_CLAIM_RULE}]}}
        # One limit for every agent role, so it is the loosest of their turn
        # budgets; a role with none (no budgets entry or no turns) leaves model
        # calls unlimited here, and the refresh check stays binding.
        agents = [name for name, role in policy.roles.items() if role.kind is RoleKind.AGENT]
        no_budget = Budgets()
        turns = [budgets.get(name, no_budget).turns for name in agents]
        if turns and all(t is not None for t in turns):
            loosest = max(t for t in turns if t is not None)
            policies["localRateLimit"] = [
                {
                    "type": "requests",
                    "maxTokens": loosest,
                    "tokensPerFill": loosest,
                    "fillInterval": NEVER_REFILL,
                    "key": PHASE_VISIT_KEY,
                }
            ]
        return policies

    def _tool_rules(self, policy: PolicyModel) -> list[dict[str, str]]:
        rules = [
            {
                "allow": (
                    f"jwt.role == {cel.string(name)} && ({cel.QUALIFIED_TOOL}) in "
                    + cel.list_of(str(tool) for tool in role.tools)
                )
            }
            for name, role in sorted(policy.roles.items())
        ]
        # The catalog role lists every tool and calls none (architecture 6.6).
        rules.append(
            {"allow": f'jwt.role == {cel.string(CATALOG_ROLE)} && mcp.methodName == "tools/list"'}
        )
        # The deny overlay can only narrow (principle 2).
        rules.append({"require": f"!has(jwt.deny) || !(({cel.QUALIFIED_TOOL}) in jwt.deny)"})
        return rules

    def _budget_entries(self, budgets: Mapping[str, Budgets]) -> list[dict[str, Any]]:
        limited = {name: b.tool_calls for name, b in budgets.items() if b.tool_calls is not None}
        if len(limited) > MAX_BUDGET_ENTRIES:
            raise PolicyCompileError(
                f"{len(limited)} roles have tool-call budgets; agentgateway accepts at most "
                f"{MAX_BUDGET_ENTRIES} rate-limit entries"
            )
        exempt = cel.list_of(self._job_status_tools)
        return [
            {
                "condition": (
                    f'mcp.methodName == "tools/call" && jwt.role == {cel.string(name)} '
                    f"&& !(mcp.tool.name in {exempt})"
                ),
                "type": "requests",
                "maxTokens": calls,
                "tokensPerFill": calls,
                "fillInterval": NEVER_REFILL,
                "key": "jwt.sub",
            }
            for name, calls in sorted(limited.items())
        ]


def _engine_roles(policy: PolicyModel) -> list[str]:
    return sorted(name for name, role in policy.roles.items() if role.kind is RoleKind.ENGINE)


def guardrail_processor(policy: PolicyModel) -> dict[str, Any]:
    """The policy part of the ``mcpGuardrails`` remote processor for ``policy``."""
    risky = cel.list_of(str(tool) for tool in policy.risky)
    return {
        "methods": dict(GUARDED_METHODS),
        "metadata": {
            "sub": "jwt.sub",
            "tool": cel.QUALIFIED_TOOL,
            "risky": f"({cel.QUALIFIED_TOOL}) in {risky}",
        },
        "failureMode": "failClosed",
    }


def _dump(value: dict[str, Any]) -> str:
    return yaml.safe_dump(value, sort_keys=False, width=10_000, allow_unicode=False)


def run_binding(engine_roles: Iterable[str] = ()) -> str:
    """The rule that keeps a token on its own run's endpoint.

    The shared endpoint admits the ``catalog`` role and ``engine_roles``. An
    engine token there still reaches only what its role allows, and only the
    shared targets: the run binding is the path, and no run's tool server is
    mounted on ``/mcp``.
    """
    run_path = f"{cel.string(RUN_ENDPOINT_PREFIX)} + jwt.run_id + {cel.string(RUN_ENDPOINT_SUFFIX)}"
    roles = cel.list_of(sorted({CATALOG_ROLE, *engine_roles}))
    shared = f"jwt.role in {roles} && request.path == {cel.string(SHARED_ENDPOINT)}"
    return f"request.path == {run_path} || ({shared})"
