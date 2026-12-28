"""The fake gateway against the policy model, on the case table the policy suite shares (plan 2.6).

Every pull request runs this: the fake gateway lists and refuses exactly what
each in-tree domain's policy model says, for every role (engine-only tools
included), the ``deny`` overlay and a tool no server serves. The policy suite
(``make policy-test``) runs the same table through a real agentgateway and
requires it to see the same, which is what shows the two gateways agree.
"""

from __future__ import annotations

import asyncio

import pytest

from governor_core.engine import resolve_domain
from governor_core.policy.model import RoleKind
from governor_core.ports.domain import DOMAIN_PORT
from governor_core.registry import Registry
from governor_testkit.gateway.agreement import (
    NOT_SERVED_TOOL,
    Verdict,
    authorization_cases,
    expected_observation,
    observe_fake,
)

DOMAINS = ("example", "data-science")


@pytest.mark.parametrize("domain", DOMAINS)
def test_the_fake_gateway_does_what_the_policy_model_says(domain: str) -> None:
    policy = resolve_domain(Registry(DOMAIN_PORT).create(domain)).policy
    cases = authorization_cases(policy)
    fake = asyncio.run(observe_fake(policy, cases))
    assert expected_observation(policy, cases).differences(fake) == []


@pytest.mark.parametrize("domain", DOMAINS)
def test_the_case_table_covers_what_plan_2_6_names(domain: str) -> None:
    policy = resolve_domain(Registry(DOMAIN_PORT).create(domain)).policy
    cases = authorization_cases(policy)
    expected = expected_observation(policy, cases).verdicts
    engine = {n for n, r in policy.roles.items() if r.kind is RoleKind.ENGINE}
    agents = {n for n, r in policy.roles.items() if r.kind is RoleKind.AGENT}
    engine_only = {t for n in engine for t in policy.roles[n].tools} - {
        t for n in agents for t in policy.roles[n].tools
    }
    # A call outside the role, and an agent token calling an engine-only tool.
    assert any(
        c.grant.role in agents and c.tool in engine_only and v is Verdict.REFUSED
        for c, v in expected.items()
    )
    # A tool on the token's deny list.
    assert any(c.tool in c.grant.deny and v is Verdict.REFUSED for c, v in expected.items())
    # A tool tools/list never advertised.
    assert any(c.tool.tool == NOT_SERVED_TOOL and c.grant.role in engine for c in expected), (
        "the unserved tool is tried with the widest role"
    )
    # And calls that pass, so a gateway that refuses everything fails.
    assert any(v is Verdict.SERVED for v in expected.values())
