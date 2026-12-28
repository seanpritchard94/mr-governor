"""The authorization cases the fake gateway models, for comparing it with the real one (plan 2.6).

The fake gateway enforces the policy model in process (plan 0.6). Plan 2.6
asks that it be shown to agree with agentgateway on the cases it models:
roles, the ``deny`` overlay and engine-only tools. This module holds the one
case table both sides run:

- :func:`authorization_cases` builds the table from a domain's policy model:
  every role (agent and engine roles, the ``catalog`` role and a role the
  policy does not know) against every catalog tool, a tool no server serves
  (so ``tools/list`` never advertised it), and each role with its first
  tool on the token's ``deny`` overlay;
- :func:`expected_observation` is what the policy model says of each case;
- :func:`observe_fake` runs the table through :class:`FakeGateway`, in front
  of :func:`catalog_stub` servers;
- the policy suite (``apps/mrg-cli/tests/policy``) runs the same table
  through a real agentgateway container and requires the two observations
  to be equal.

Token checks (expiry, audience, signature), the run binding and network
isolation are not cases here: only the real gateway and the compose stack
can show them (plan 2.6).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from mcp.server import Server
from mcp.server.context import ServerRequestContext
from mcp.types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)

from governor_core.policy.model import CATALOG_ROLE, PolicyModel
from governor_core.policy.names import QualifiedTool
from governor_core.ports.tools import ToolAuthorizationError
from governor_core.types.tools import ToolCall
from governor_testkit.credentials import TokenClaims
from governor_testkit.gateway.fake import FakeGateway

__all__ = [
    "AGREEMENT_RUN",
    "NOT_SERVED_TOOL",
    "UNKNOWN_ROLE",
    "AuthorizationCase",
    "Grant",
    "Observation",
    "Verdict",
    "authorization_cases",
    "catalog_stub",
    "expected_observation",
    "observe_fake",
    "served_answer",
]

UNKNOWN_ROLE = "nobody.at-all"
"""A role no policy declares: it holds nothing."""

NOT_SERVED_TOOL = "not_a_tool"
"""A tool name no target serves, so no ``tools/list`` ever advertises it."""

AGREEMENT_RUN = "run-a"
"""The run the cases' tokens and targets belong to."""


class Verdict(StrEnum):
    """What the gateway did with one ``tools/call``."""

    SERVED = "served"
    """The call reached the target's server, which answered."""
    REFUSED = "refused"
    """Refused as a role denial: JSON-RPC ``-32602 "unknown resource"``."""


@dataclass(frozen=True, slots=True)
class Grant:
    """A token's role and its ``deny`` overlay: what one session is opened with."""

    role: str
    deny: tuple[QualifiedTool, ...] = ()

    def deny_claim(self) -> list[str]:
        return [str(tool) for tool in self.deny]

    def __str__(self) -> str:
        return f"{self.role} deny={self.deny_claim()}" if self.deny else self.role


@dataclass(frozen=True, slots=True)
class AuthorizationCase:
    """One ``tools/call`` of ``tool`` with a token holding ``grant``."""

    grant: Grant
    tool: QualifiedTool

    def __str__(self) -> str:
        return f"{self.grant} -> {self.tool}"


@dataclass(frozen=True, slots=True)
class Observation:
    """What a gateway listed for each grant and did with each case."""

    listed: Mapping[Grant, frozenset[QualifiedTool]]
    verdicts: Mapping[AuthorizationCase, Verdict]

    def differences(self, other: Observation) -> list[str]:
        """Every grant and case where ``other`` saw something else, as readable lines."""
        lines = []
        for grant in sorted(set(self.listed) | set(other.listed), key=str):
            mine, theirs = self.listed.get(grant), other.listed.get(grant)
            if mine != theirs:
                lines.append(f"tools/list for {grant}: {_names(mine)} vs {_names(theirs)}")
        for case in sorted(set(self.verdicts) | set(other.verdicts), key=str):
            mine_v, theirs_v = self.verdicts.get(case), other.verdicts.get(case)
            if mine_v != theirs_v:
                lines.append(f"{case}: {mine_v} vs {theirs_v}")
        return lines


def _names(tools: frozenset[QualifiedTool] | None) -> str:
    return "absent" if tools is None else str(sorted(str(t) for t in tools))


def authorization_cases(policy: PolicyModel) -> list[AuthorizationCase]:
    """The case table for ``policy``: every grant against every catalog tool and an unserved one."""
    catalog = sorted(policy.catalog, key=str)
    unserved = [
        QualifiedTool(target=target, tool=NOT_SERVED_TOOL)
        for target in sorted({tool.target for tool in catalog})
    ]
    grants = [Grant(role) for role in (*sorted(policy.roles), CATALOG_ROLE, UNKNOWN_ROLE)]
    for name in sorted(policy.roles):
        held = sorted(policy.roles[name].tools, key=str)
        if held:
            # The overlay may also name a tool the role never held.
            grants.append(Grant(name, deny=(held[0], *unserved[:1])))
    return [AuthorizationCase(grant, tool) for grant in grants for tool in [*catalog, *unserved]]


def _grants(cases: Iterable[AuthorizationCase]) -> list[Grant]:
    return sorted({case.grant for case in cases}, key=str)


def expected_observation(policy: PolicyModel, cases: list[AuthorizationCase]) -> Observation:
    """What the policy model says each grant lists and each case gets."""
    listed = {
        grant: policy.visible_tools(grant.role, grant.deny) & policy.catalog
        for grant in _grants(cases)
    }
    verdicts = {
        case: (
            Verdict.SERVED
            if case.tool in policy.catalog
            and policy.allows(case.grant.role, case.tool, deny=case.grant.deny)
            else Verdict.REFUSED
        )
        for case in cases
    }
    return Observation(listed, verdicts)


def served_answer(run_id: str, tool: QualifiedTool) -> dict[str, str]:
    """The answer :func:`catalog_stub` gives a call of ``tool`` on ``run_id``'s target."""
    return {"run": run_id, "target": tool.target, "tool": tool.tool}


# Any: Server is generic in its lifespan state, which the stub never reads.
def catalog_stub(run_id: str, target: str, tools: Iterable[str]) -> Server[Any]:
    """An MCP server serving ``tools`` that answers each call with :func:`served_answer`."""
    names = sorted(tools)

    async def list_tools(
        ctx: ServerRequestContext[Any, Any], params: PaginatedRequestParams | None
    ) -> ListToolsResult:
        schema = {"type": "object", "additionalProperties": True}
        return ListToolsResult(tools=[Tool(name=t, input_schema=schema) for t in names])

    async def call_tool(
        ctx: ServerRequestContext[Any, Any], params: CallToolRequestParams
    ) -> CallToolResult:
        answer = served_answer(run_id, QualifiedTool(target=target, tool=params.name))
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(answer))])

    return Server(f"{target}-{run_id}", on_list_tools=list_tools, on_call_tool=call_tool)


async def observe_fake(policy: PolicyModel, cases: list[AuthorizationCase]) -> Observation:
    """Run ``cases`` through :class:`FakeGateway` in front of one stub per catalog target."""
    gateway = FakeGateway(policy)
    for target in sorted({tool.target for tool in policy.catalog}):
        tools = [t.tool for t in policy.catalog if t.target == target]
        gateway.mount(target, catalog_stub(AGREEMENT_RUN, target, tools), run_id=AGREEMENT_RUN)
    listed: dict[Grant, frozenset[QualifiedTool]] = {}
    verdicts: dict[AuthorizationCase, Verdict] = {}
    by_grant: dict[Grant, list[AuthorizationCase]] = {}
    for case in cases:
        by_grant.setdefault(case.grant, []).append(case)
    for grant, grant_cases in sorted(by_grant.items(), key=lambda item: str(item[0])):
        claims = TokenClaims(
            sub=f"{AGREEMENT_RUN}/phase-{uuid.uuid4().hex[:8]}",
            jti=uuid.uuid4().hex,
            run_id=AGREEMENT_RUN,
            role=grant.role,
            deny=frozenset(grant.deny),
            expires_at=datetime.now(UTC) + timedelta(minutes=10),
        )
        async with gateway.session(claims) as session:
            listed[grant] = frozenset(
                QualifiedTool.parse(spec.name) for spec in await session.list_tools()
            )
            for case in grant_cases:
                try:
                    result = await session.call_tool(
                        ToolCall(id=uuid.uuid4().hex, name=str(case.tool), arguments={})
                    )
                except ToolAuthorizationError:
                    verdicts[case] = Verdict.REFUSED
                    continue
                answer = json.loads(result.text) if not result.is_error else None
                if answer != served_answer(AGREEMENT_RUN, case.tool):
                    raise AssertionError(f"{case}: the fake answered {result.text!r}")
                verdicts[case] = Verdict.SERVED
    return Observation(listed, verdicts)
