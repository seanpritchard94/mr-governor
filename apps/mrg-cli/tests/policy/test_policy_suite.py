"""The policy suite (plan 2.2 and section 6): the compiled policy in a real agentgateway.

For each in-tree domain, the checked-in compiled policy
(``infra/agentgateway/policy/<domain>/``) runs in one agentgateway container,
built from ``infra/agentgateway`` (the pinned release), in front of stub MCP
targets registered for two runs, ``run-a`` and ``run-b``. Each stub serves
every tool of the domain's catalog for its target, engine-only tools included,
and answers a call with its run and the tool's name. The checks compare what
the gateway does with what the domain's resolved policy model says:

- every role's allow and deny matrix: ``tools/list`` shows exactly the role's
  tools, every catalog tool the role holds is callable, and every other tool
  is refused with JSON-RPC ``-32602 "unknown resource"``; the same for the
  engine role, the ``catalog`` role (lists every tool, calls none) and a role
  the policy does not know (holds nothing);
- the ``deny`` overlay: it removes a tool from the list and refuses its call;
- the run binding: a token reaches its own run's endpoint and its own run's
  stub, and gets HTTP 403 on another run's endpoint, without a ``run_id``,
  and on the shared endpoint (which only the ``catalog`` role may use);
- the tool-call budget: a visit's ``sub`` gets its budget of calls and no
  more, and job-status calls are not counted.

Tokens come from the engine's own issuer (``identity-local``, plan 2.1:
RS256 with a ``kid``, architecture 7.1's claims and 2.1's subject shapes),
with a key store made for the test, and the gateway verifies them against a
JWKS file holding that issuer's keys. A token with no ``run_id``, which the
issuer never mints, is signed by hand with a second published key. What this
does not prove: the deployed configuration (2.3: TLS, the remote JWKS,
routing to launched containers), token expiry and signature checks (2.6),
and network isolation (2.5).

Run with ``make policy-test`` (needs Docker); skipped unless ``MRG_POLICY=1``.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import secrets
import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx2
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from mcp.server import Server
from mcp.server.context import ServerRequestContext
from mcp_types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)

from governor_core.engine import resolve_domain
from governor_core.engine.tokens import ENGINE_AUDIENCE, PHASE_AUDIENCE
from governor_core.lifecycle.loader import ResolvedLifecycle
from governor_core.policy.model import CATALOG_ROLE, PolicyModel, RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.ports.credentials import TokenRequest
from governor_core.ports.domain import DOMAIN_PORT
from governor_core.registry import Registry
from governor_gateway_agentgateway import POLICIES_FILE, AgentgatewayPolicyCompiler
from governor_identity_local.issuer import LocalCredentialIssuer
from governor_identity_local.rotation import RotationPolicy
from governor_launcher_docker.gateway import run_endpoint_path
from governor_mcp_kit.protocol import JOB_STATUS_TOOL
from governor_mrg_cli.policy import DEFAULT_OUT, compile_domain
from governor_testkit.gateway.http import serve_asgi

pytestmark = [
    pytest.mark.policy,
    pytest.mark.skipif(os.environ.get("MRG_POLICY") != "1", reason="needs Docker (MRG_POLICY=1)"),
]

ROOT = Path(__file__).parents[4]
POLICY_DIR = ROOT / DEFAULT_OUT
GATEWAY_BUILD = ROOT / "infra" / "agentgateway"
GATEWAY_IMAGE = "mr-governor/agentgateway:policy-suite"
DOMAINS = ("example", "data-science")
RUNS = ("run-a", "run-b")
ISSUER = "https://engine:8443"
"""The engine's issuer in the compose stack (plan 2.1)."""
RAW_KID = "policy-suite-raw"
UNKNOWN_ROLE = "nobody.at-all"
SHARED_TARGET = "shared"
SHARED_TOOL = QualifiedTool(target=SHARED_TARGET, tool="ping")
PROTOCOL_VERSION = "2025-06-18"
# The container reaches the host's stub servers by this name (Docker Desktop
# provides it; on Linux --add-host maps it to the host gateway).
HOST_ALIAS = "host.docker.internal"

# Any: JSON-RPC bodies and YAML documents, read field by field.
type Json = Any


def wire(tool: QualifiedTool) -> str:
    """agentgateway's multiplexed name for ``tool`` (decision record 0001)."""
    return f"{tool.target}_{tool.tool}"


# ----- tokens -----------------------------------------------------------------


class Signer:
    """Phase, engine and catalog tokens from the engine's real issuer (identity-local,
    plan 2.1), plus hand-made tokens for the claim shapes it refuses to mint
    (no ``run_id``), signed with a second key the JWKS also publishes."""

    def __init__(self, key_dir: Path, engine_roles: frozenset[str]) -> None:
        self.engine_roles = engine_roles
        self.issuer = LocalCredentialIssuer(
            key_dir,
            issuer=ISSUER,
            policy=RotationPolicy(
                rotate_every=timedelta(days=1),
                publish_ahead=timedelta(hours=1),
                max_token_ttl=timedelta(hours=1),
            ),
        )
        self.raw_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self._visits = itertools.count(1)

    def jwks(self) -> str:
        keys: dict[str, Json] = asyncio.run(self.issuer.jwks())
        jwk = json.loads(RSAAlgorithm.to_jwk(self.raw_key.public_key()))
        jwk.update({"kid": RAW_KID, "use": "sig", "alg": "RS256"})
        return json.dumps({"keys": [*keys["keys"], jwk]})

    def token(
        self,
        role: str,
        run_id: str | None = "run-a",
        *,
        deny: list[str] | None = None,
        sub: str | None = None,
    ) -> str:
        """A token for ``role`` with 2.1's subject shape (``<run>/phase-<n>``,
        ``<run>/engine``, ``<run>/catalog``); a fresh visit unless ``sub`` is given."""
        if run_id is None:
            return self._raw(role)
        if sub is None:
            kind = {CATALOG_ROLE: "catalog"}.get(role)
            if kind is None and role in self.engine_roles:
                kind = "engine"
            sub = f"{run_id}/{kind or f'phase-{next(self._visits)}'}"
        request = TokenRequest(
            run_id=run_id,
            sub=sub,
            role=role,
            deny=frozenset(QualifiedTool.parse(t) for t in deny or ()),
            mem_scope="policy-suite",
            audience=ENGINE_AUDIENCE if sub.endswith(("/engine", "/catalog")) else PHASE_AUDIENCE,
            ttl=timedelta(minutes=10),
        )
        issued = asyncio.run(self.issuer.mint(request))
        return issued.token.get_secret_value()

    def _raw(self, role: str) -> str:
        """A token with no ``run_id`` claim, which the issuer never mints."""
        now = int(time.time())
        claims: dict[str, Json] = {
            "iss": ISSUER,
            "aud": list(PHASE_AUDIENCE),
            "sub": "no-run/phase-1",
            "role": role,
            "deny": [],
            "iat": now,
            "exp": now + 600,
            "jti": uuid.uuid4().hex,
        }
        pem = self.raw_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        return jwt.encode(claims, pem, algorithm="RS256", headers={"kid": RAW_KID})


# ----- stub targets --------------------------------------------------------------


def stub_server(run_id: str, target: str, tools: list[str]) -> Server[Any]:
    """An MCP server that serves ``tools`` and answers each call with its run and name."""

    async def list_tools(
        ctx: ServerRequestContext[Any, Any], params: PaginatedRequestParams | None
    ) -> ListToolsResult:
        schema = {"type": "object", "additionalProperties": True}
        return ListToolsResult(tools=[Tool(name=t, input_schema=schema) for t in sorted(tools)])

    async def call_tool(
        ctx: ServerRequestContext[Any, Any], params: CallToolRequestParams
    ) -> CallToolResult:
        answer = json.dumps({"run": run_id, "target": target, "tool": params.name})
        return CallToolResult(content=[TextContent(type="text", text=answer)])

    return Server(f"{target}-{run_id}", on_list_tools=list_tools, on_call_tool=call_tool)


# ----- a raw MCP client --------------------------------------------------------------


@dataclass
class Reply:
    status: int
    body: Json
    text: str

    @property
    def error(self) -> Json:
        return self.body.get("error") if isinstance(self.body, dict) else None

    @property
    def result(self) -> Json:
        return self.body.get("result") if isinstance(self.body, dict) else None


def _parse(response: httpx2.Response) -> Reply:
    text = response.text
    body: Json = None
    try:
        if "text/event-stream" in response.headers.get("content-type", ""):
            data = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
            body = json.loads(data[-1]) if data else None
        elif text:
            body = json.loads(text)
    except json.JSONDecodeError:
        body = None
    return Reply(response.status_code, body, text)


@dataclass
class Session:
    """One token's MCP session on one endpoint, spoken as raw JSON-RPC so every
    status and error body is visible."""

    http: httpx2.Client
    url: str
    token: str
    session_id: str | None = None
    _ids: Iterator[int] = field(default_factory=lambda: iter(range(1, 1_000_000)))

    def _post(self, message: Json) -> Reply:
        headers = {
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
            "mcp-protocol-version": PROTOCOL_VERSION,
            "authorization": f"Bearer {self.token}",
        }
        if self.session_id:
            headers["mcp-session-id"] = self.session_id
        return _parse(self.http.post(self.url, headers=headers, json=message))

    def rpc(self, method: str, params: Json) -> Reply:
        return self._post(
            {"jsonrpc": "2.0", "id": next(self._ids), "method": method, "params": params}
        )

    def initialize(self) -> Reply:
        response = self.http.post(
            self.url,
            headers={
                "content-type": "application/json",
                "accept": "application/json, text/event-stream",
                "authorization": f"Bearer {self.token}",
            },
            json={
                "jsonrpc": "2.0",
                "id": 0,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "mrg-policy-suite", "version": "1"},
                },
            },
        )
        reply = _parse(response)
        if reply.status == 200:
            self.session_id = response.headers.get("mcp-session-id")
            self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return reply

    def list_tools(self) -> set[str]:
        reply = self.rpc("tools/list", {})
        assert reply.status == 200 and reply.result is not None, reply.text
        return {tool["name"] for tool in reply.result["tools"]}

    def call(self, name: str) -> Reply:
        return self.rpc("tools/call", {"name": name, "arguments": {}})


# ----- the gateway -----------------------------------------------------------------


@dataclass
class Gateway:
    domain: str
    resolved: ResolvedLifecycle
    signer: Signer
    base: str
    http: httpx2.Client

    @property
    def policy(self) -> PolicyModel:
        return self.resolved.policy

    def session(self, token: str, path: str = "/runs/run-a/mcp") -> Session:
        session = Session(self.http, self.base + path, token)
        reply = session.initialize()
        assert reply.status == 200, f"{path}: initialize got HTTP {reply.status}: {reply.text}"
        return session

    def open(self, role: str, run_id: str = "run-a", **claims: Any) -> Session:
        return self.session(self.signer.token(role, run_id, **claims), f"/runs/{run_id}/mcp")


def _docker(*args: str) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def _published(container: str, port: int) -> int:
    return int(_docker("port", container, str(port)).splitlines()[0].rsplit(":", 1)[1])


def gateway_config(policies: Json, endpoints: dict[str, dict[str, str]], shared: str) -> Json:
    """The test deployment around the compiled policies: a plain-HTTP MCP listener,
    jwtAuth against a JWKS file, one endpoint per run and a shared target on ``/mcp``."""
    return {
        "config": {
            "adminAddr": "127.0.0.1:15000",
            "readinessAddr": "0.0.0.0:15021",
            "session": {"key": secrets.token_hex(32)},
            "logging": {"format": "json", "level": "info"},
        },
        "gateways": {"mcp": {"port": 3000}},
        "mcp": {
            "gateways": "mcp",
            "prefixMode": "always",
            "policies": {
                "jwtAuth": {
                    "mode": "strict",
                    "issuer": ISSUER,
                    "audiences": ["mcp-gateway"],
                    "jwks": {"file": "/gateway/jwks.json"},
                },
                **policies,
            },
            "targets": [{"name": SHARED_TARGET, "mcp": {"host": shared}}],
            "endpoints": [
                {
                    "path": run_endpoint_path(run),
                    "targets": [
                        {"name": target, "mcp": {"host": url}}
                        for target, url in sorted(targets.items())
                    ],
                    # A rule an endpoint adds (as the launcher may, 2.3) must not
                    # widen the compiled binding: this one holds for any token.
                    "policies": {"authorization": {"rules": [{"require": 'jwt.sub != ""'}]}},
                }
                for run, targets in sorted(endpoints.items())
            ],
        },
    }


@pytest.fixture(scope="module")
def gateway_image() -> str:
    if shutil.which("docker") is None:
        pytest.fail("the policy suite needs Docker")
    _docker("build", "--quiet", "-t", GATEWAY_IMAGE, str(GATEWAY_BUILD))
    return GATEWAY_IMAGE


@pytest.fixture(scope="module", params=DOMAINS)
def gw(
    request: pytest.FixtureRequest, gateway_image: str, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Gateway]:
    domain_name: str = request.param
    domain = Registry(DOMAIN_PORT).create(domain_name)
    checked_in = POLICY_DIR / domain.name / POLICIES_FILE
    compiled = compile_domain(domain, AgentgatewayPolicyCompiler()).files[POLICIES_FILE]
    assert checked_in.read_text("utf-8") == compiled, "stale: run `make policy` first"
    resolved = resolve_domain(domain)
    targets = sorted({tool.target for tool in resolved.policy.catalog})

    work = tmp_path_factory.mktemp(f"policy-{domain.name}")
    engine_roles = frozenset(
        name for name, role in resolved.policy.roles.items() if role.kind is RoleKind.ENGINE
    )
    signer = Signer(tmp_path_factory.mktemp(f"keys-{domain.name}"), engine_roles)
    with ExitStack() as stack:
        endpoints: dict[str, dict[str, str]] = {}
        for run in RUNS:
            endpoints[run] = {}
            for target in targets:
                tools = [t.tool for t in resolved.policy.catalog if t.target == target]
                url = stack.enter_context(
                    serve_asgi(
                        stub_server(run, target, tools).streamable_http_app(
                            streamable_http_path="/mcp", host="0.0.0.0"
                        ),
                        name=f"{target} stub for {run}",
                        host="0.0.0.0",  # the gateway container dials in
                    )
                )
                endpoints[run][target] = _container_url(url)
        shared = stack.enter_context(
            serve_asgi(
                stub_server("shared", SHARED_TARGET, [SHARED_TOOL.tool]).streamable_http_app(
                    streamable_http_path="/mcp", host="0.0.0.0"
                ),
                name="shared stub",
                host="0.0.0.0",
            )
        )
        config = gateway_config(
            yaml.safe_load(checked_in.read_text("utf-8")), endpoints, _container_url(shared)
        )
        (work / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (work / "jwks.json").write_text(signer.jwks())
        # The gateway runs as its own user (65532): on a Linux host it must be
        # able to enter the directory, which pytest creates as 0700.
        work.chmod(0o755)
        for name in ("config.yaml", "jwks.json"):
            (work / name).chmod(0o644)

        container = _docker(
            "run",
            "--detach",
            "--add-host",
            f"{HOST_ALIAS}:host-gateway",
            "--volume",
            f"{work}:/gateway:ro",
            "--publish",
            "127.0.0.1::3000",
            "--publish",
            "127.0.0.1::15021",
            gateway_image,
        )
        stack.callback(_docker, "rm", "--force", container)
        http = stack.enter_context(httpx2.Client(timeout=20))
        _wait_ready(http, container)
        yield Gateway(
            domain.name, resolved, signer, f"http://127.0.0.1:{_published(container, 3000)}", http
        )


def _container_url(host_url: str) -> str:
    port = host_url.rsplit(":", 1)[1]
    return f"http://{HOST_ALIAS}:{port}/mcp"


def _wait_ready(http: httpx2.Client, container: str) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if _docker("inspect", "--format", "{{.State.Running}}", container) != "true":
            break
        try:
            ready = f"http://127.0.0.1:{_published(container, 15021)}/healthz/ready"
            if http.get(ready).status_code == 200:
                return
        except httpx2.HTTPError, RuntimeError:
            pass
        time.sleep(0.2)
    logs = subprocess.run(
        ["docker", "logs", container], capture_output=True, text=True, check=False
    )
    pytest.fail(f"agentgateway did not become ready:\n{(logs.stdout + logs.stderr)[-3000:]}")


# ----- helpers for the checks ---------------------------------------------------------


def _served(reply: Reply, gw: Gateway, tool: QualifiedTool, run_id: str = "run-a") -> bool:
    """Whether the call reached ``run_id``'s stub for ``tool``."""
    if reply.status != 200 or reply.result is None or reply.result.get("isError"):
        return False
    answer = json.loads(reply.result["content"][0]["text"])
    return bool(answer == {"run": run_id, "target": tool.target, "tool": tool.tool})


def _refused_by_role(reply: Reply) -> bool:
    return reply.status == 400 and reply.error == {"code": -32602, "message": "unknown resource"}


def _matrix_mismatches(gw: Gateway, role: str) -> list[str]:
    """Every tool where the gateway disagrees with the policy model for ``role``."""
    policy = gw.policy
    session = gw.open(role)
    problems = []
    listed = session.list_tools()
    expected = {wire(t) for t in policy.visible_tools(role)}
    if listed != expected:
        problems.append(
            f"tools/list: extra {sorted(listed - expected)}, missing {sorted(expected - listed)}"
        )

    def check(tool: QualifiedTool) -> str | None:
        # A fresh visit for each call, so no budget runs out mid-matrix.
        reply = gw.open(role).call(wire(tool))
        allowed = policy.allows(role, tool)
        if allowed and not _served(reply, gw, tool):
            return f"{tool}: allowed by the policy, but got HTTP {reply.status} {reply.text[:200]}"
        if not allowed and not _refused_by_role(reply):
            return f"{tool}: refused by the policy, but got HTTP {reply.status} {reply.text[:200]}"
        return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        problems += [p for p in pool.map(check, sorted(policy.catalog, key=str)) if p]
    return problems


# ----- the checks --------------------------------------------------------------------


def test_every_role_gets_exactly_its_tools(gw: Gateway) -> None:
    roles = sorted(gw.policy.roles)
    assert any(gw.policy.roles[r].kind is RoleKind.ENGINE for r in roles), "an engine role"
    problems = {role: _matrix_mismatches(gw, role) for role in roles}
    assert {role: p for role, p in problems.items() if p} == {}


def test_agent_roles_cannot_call_engine_only_tools(gw: Gateway) -> None:
    engine = next(r for r in gw.policy.roles.values() if r.kind is RoleKind.ENGINE)
    agent = next(r for r in gw.policy.roles.values() if r.kind is RoleKind.AGENT)
    engine_only = sorted(engine.tools - agent.tools, key=str)
    assert engine_only, "the engine role holds tools the agent role does not"
    for tool in engine_only:
        assert _refused_by_role(gw.open(agent.name).call(wire(tool))), tool
        assert _served(gw.open(engine.name).call(wire(tool)), gw, tool), tool


def test_the_catalog_role_lists_every_tool_and_calls_none(gw: Gateway) -> None:
    session = gw.open(CATALOG_ROLE)
    assert session.list_tools() == {wire(t) for t in gw.policy.catalog}
    for tool in sorted(gw.policy.catalog, key=str):
        assert _refused_by_role(session.call(wire(tool))), tool


def test_an_unknown_role_holds_nothing(gw: Gateway) -> None:
    session = gw.open(UNKNOWN_ROLE)
    assert session.list_tools() == set()
    for tool in sorted(gw.policy.catalog, key=str)[:10]:
        assert _refused_by_role(session.call(wire(tool))), tool


def test_the_deny_overlay_removes_a_tool_from_the_list_and_refuses_it(gw: Gateway) -> None:
    for role in sorted(gw.policy.roles.values(), key=lambda r: r.name):
        held = sorted(role.tools, key=str)
        if len(held) < 2:
            continue
        denied, kept = held[0], held[1]
        session = gw.open(role.name, deny=[str(denied), "notes/not-a-tool"])
        listed = session.list_tools()
        assert wire(denied) not in listed and wire(kept) in listed, role.name
        assert _refused_by_role(session.call(wire(denied))), (role.name, denied)
        assert _served(session.call(wire(kept)), gw, kept), (role.name, kept)


def test_a_token_reaches_only_its_own_runs_endpoint(gw: Gateway) -> None:
    role = next(r for r in gw.policy.roles.values() if r.kind is RoleKind.AGENT and r.tools)
    tool = min(role.tools, key=str)
    for mine, other in (("run-a", "run-b"), ("run-b", "run-a")):
        # Its own endpoint, served by its own run's stub.
        assert _served(gw.open(role.name, mine).call(wire(tool)), gw, tool, mine)
        # Another run's endpoint refuses it on every request, initialize included.
        stray = Session(gw.http, f"{gw.base}/runs/{other}/mcp", gw.signer.token(role.name, mine))
        refused = stray.initialize()
        assert refused.status == 403 and refused.text == "authorization failed", refused.text
    # No run_id claim at all, a run_id naming no endpoint, and a path that only
    # looks like the run's own: refused.
    for token, path in (
        (gw.signer.token(role.name, None), "/runs/run-a/mcp"),
        (gw.signer.token(role.name, "run-c"), "/runs/run-a/mcp"),
        (gw.signer.token(role.name, "run-a"), "/runs/run-a/mcp/"),
    ):
        assert Session(gw.http, gw.base + path, token).initialize().status == 403, path


def test_only_the_catalog_role_may_use_the_shared_endpoint(gw: Gateway) -> None:
    catalog = gw.session(gw.signer.token(CATALOG_ROLE, "run-a"), "/mcp")
    assert catalog.list_tools() == {wire(SHARED_TOOL)}
    assert _refused_by_role(catalog.call(wire(SHARED_TOOL)))
    for role in sorted(gw.policy.roles):
        token = gw.signer.token(role, "run-a")
        assert Session(gw.http, gw.base + "/mcp", token).initialize().status == 403, role


def test_a_visit_gets_its_tool_call_budget_and_no_more(gw: Gateway) -> None:
    budgets = gw.resolved.role_budgets()
    checked = 0
    for name, budget in sorted(budgets.items()):
        role = gw.policy.roles[name]
        counted = sorted((t for t in role.tools if t.tool != JOB_STATUS_TOOL), key=str)
        if budget.tool_calls is None or not counted:
            continue
        sub = f"run-a/phase-budget-{uuid.uuid4().hex[:8]}"
        session = gw.open(name, sub=sub)
        tool = counted[0]
        for n in range(budget.tool_calls):
            assert _served(session.call(wire(tool)), gw, tool), f"{name}: call {n + 1}"
        over = session.call(wire(tool))
        assert over.status == 200 and over.result["isError"], over.text
        assert "rate limit exceeded" in over.result["content"][0]["text"]
        # A refreshed token (same sub, new jti) is still over budget.
        assert gw.open(name, sub=sub).call(wire(tool)).result["isError"]
        # Job-status polls are not counted, so they still pass.
        status = QualifiedTool(target=tool.target, tool=JOB_STATUS_TOOL)
        if status in role.tools:
            assert _served(session.call(wire(status)), gw, status), name
        # Another visit of the same role has its own budget.
        assert _served(gw.open(name).call(wire(tool)), gw, tool)
        checked += 1
    assert checked, "some role has a tool-call budget"
