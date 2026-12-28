"""``McpToolSession`` against the ``ToolSession`` contract, over real streamable HTTP.

The gateway is the testkit's :class:`HttpGateway`: the policy model served
the way agentgateway serves it (``<target>_<tool>`` names, ``-32602
"unknown resource"`` denials, one endpoint per run), on a localhost socket.
"""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import timedelta

import pytest
from pydantic import SecretStr

from governor_core.policy import PolicyModel, Role, RoleKind
from governor_core.ports.credentials import TokenRequest
from governor_core.ports.tools import ToolSession
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS
from governor_runtime.jobs import JobPolling
from governor_runtime.mcp_session import open_mcp_session
from governor_testkit.contracts._support import run
from governor_testkit.contracts.tools import (
    CONTRACT_ROLE,
    DENIED,
    GRANTED,
    OpenSession,
    ToolSessionContract,
)
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.gateway.http import HttpGateway, serve_http_gateway
from governor_testkit.sample_server import SAMPLE_TARGET, sample_server

RUN = "run-contract"


async def _no_wait(seconds: float) -> None:
    return None


NO_WAIT = JobPolling(sleep=_no_wait)


@pytest.fixture(scope="module")
def served() -> Iterator[tuple[str, SecretStr]]:
    issuer = FakeCredentialIssuer()
    role = Role(name=CONTRACT_ROLE, kind=RoleKind.AGENT, tools=GRANTED)
    gateway = HttpGateway(PolicyModel(roles={role.name: role}, catalog=GRANTED | {DENIED}), issuer)
    gateway.mount(SAMPLE_TARGET, sample_server(), run_id=RUN)
    token = run(
        issuer.mint(
            TokenRequest(
                sub="visit-1",
                run_id=RUN,
                role=CONTRACT_ROLE,
                audience=("mcp-gateway",),
                ttl=timedelta(hours=1),
            )
        )
    ).token
    with serve_http_gateway(gateway) as base:
        yield f"{base}/runs/{RUN}/mcp", token


class TestMcpToolSession(ToolSessionContract):
    @pytest.fixture
    def open_session(self, served: tuple[str, SecretStr]) -> OpenSession:
        url, token = served

        @asynccontextmanager
        async def open_one() -> AsyncIterator[ToolSession]:
            async with open_mcp_session(
                url, token, denials=AGENTGATEWAY_DENIALS, jobs=NO_WAIT
            ) as session:
                yield session

        return open_one
