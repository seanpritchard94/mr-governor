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
  and on the shared endpoint (which only the ``catalog`` role and the engine
  roles may use, plan 4.3);
- the tool-call budget: a visit's ``sub`` gets its budget of calls and no
  more, and job-status calls are not counted;
- a target that is down (memory-service, on a third run's endpoint) drops
  out of the session under ``failureMode: failOpen``: the endpoint still
  serves the role's other tools and only the memory call fails (plan 4.4).

From 2.6 it is also the security suite's real-gateway half (plan 2.6):

- token checks: an expired token, one not yet valid, the wrong audience or
  issuer, a bad signature, a tampered payload and an unsigned token each get
  HTTP 401, while the same hand-signed token with good claims is served;
- the fake gateway agrees with the real one: the case table of
  :mod:`governor_testkit.gateway.agreement` (every role against every
  catalog tool, engine-only tools included, the ``deny`` overlay, and a tool
  no ``tools/list`` advertised) runs through both, and they see the same;
- token refresh against the gateway's own record: the engine's real run API
  (``build_app`` with ``VisitTokens`` and the access-log receiver) runs in
  process, the gateway exports its access log to it as in the compose stack,
  and a visit's token is refused renewal once the gateway has recorded its
  tool-call budget, once its deadline has passed (and the gateway refuses
  the expired token too), and once the visit has finished.

Tokens come from the engine's own issuer (``identity-local``, plan 2.1:
RS256 with a ``kid``, architecture 7.1's claims and 2.1's subject shapes),
with a key store made for the test, and the gateway verifies them against a
JWKS file holding that issuer's keys. Tokens with claim shapes the issuer
never mints (no ``run_id``, a past ``exp``, another audience) are signed by
hand with a second published key. What this does not prove: the deployed
configuration (TLS, the remote JWKS, routing to launched containers, the
tool server's visit fence) and network isolation, which the compose layer's
security tests cover (``apps/mrg-cli/tests/compose/test_security.py``).

Run with ``make policy-test`` (needs Docker); skipped unless ``MRG_POLICY=1``.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import secrets
import shutil
import socket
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

from governor_core.engine import resolve_domain
from governor_core.engine.tokens import ENGINE_AUDIENCE, PHASE_AUDIENCE, VisitTokens
from governor_core.lifecycle.loader import ResolvedLifecycle
from governor_core.lifecycle.schema import Budgets
from governor_core.memory import MEMORY_TARGET, RECALL_MEMORY
from governor_core.policy.model import CATALOG_ROLE, PolicyModel, RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.ports.credentials import TokenRequest
from governor_core.ports.domain import DOMAIN_PORT
from governor_core.registry import Registry
from governor_engine.api import build_app
from governor_engine.wiring import access_log_receiver
from governor_gateway_agentgateway import (
    AGENTGATEWAY_MODEL_LIMIT,
    COST_CATALOG_FILE,
    GATEWAY_PROVIDERS,
    LLM_POLICIES_FILE,
    POLICIES_FILE,
    AgentgatewayPolicyCompiler,
)
from governor_gateway_agentgateway.call_log import AccessLogCallLog
from governor_identity_local.issuer import LocalCredentialIssuer
from governor_identity_local.rotation import RotationPolicy
from governor_launcher_docker.gateway import run_endpoint_path
from governor_mcp_kit.protocol import JOB_STATUS_TOOL
from governor_mrg_cli.policy import DEFAULT_OUT, compile_domain
from governor_testkit.gateway.agreement import (
    UNKNOWN_ROLE,
    AuthorizationCase,
    Grant,
    Observation,
    Verdict,
    authorization_cases,
    catalog_stub,
    expected_observation,
    observe_fake,
    served_answer,
)
from governor_testkit.gateway.http import serve_asgi
from governor_testkit.mock_llm.script import MockError, MockScript, MockTurn
from governor_testkit.mock_llm.server import MockLlm, provider_app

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
DOWN_RUN = "run-down"
"""A run whose memory-service is down: its endpoint must keep serving (plan 4.4)."""
ISSUER = "https://engine:8443"
"""The engine's issuer in the compose stack (plan 2.1)."""
RAW_KID = "policy-suite-raw"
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
        return self.forge(role, sub="no-run/phase-1", run_id=None)

    def forge(
        self,
        role: str,
        *,
        run_id: str | None = "run-a",
        sub: str | None = None,
        key: rsa.RSAPrivateKey | None = None,
        kid: str = RAW_KID,
        algorithm: str = "RS256",
        **claims: Json,
    ) -> str:
        """A hand-signed token: good claims for ``role`` on ``run_id``, less ``claims``.

        Signed with the second published key unless ``key`` names another;
        a claim given as ``None`` is left out.
        """
        now = int(time.time())
        body: dict[str, Json] = {
            "iss": ISSUER,
            "aud": list(PHASE_AUDIENCE),
            "sub": sub or f"{run_id}/phase-{next(self._visits)}",
            "run_id": run_id,
            "role": role,
            "deny": [],
            "iat": now,
            "nbf": now,
            "exp": now + 600,
            "jti": uuid.uuid4().hex,
        }
        body.update(claims)
        body = {name: value for name, value in body.items() if value is not None}
        if algorithm == "none":
            return jwt.encode(body, "", algorithm="none", headers={"kid": kid})
        pem = (key or self.raw_key).private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        return jwt.encode(body, pem, algorithm=algorithm, headers={"kid": kid})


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
            # As the deployed gateway (infra/agentgateway/config.yaml, plan 4.4):
            # a target that is down drops out instead of failing the endpoint.
            "failureMode": "failOpen",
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


def _checked_in_policy(domain_name: str) -> tuple[Json, ResolvedLifecycle]:
    """The domain's checked-in compiled policy, required current, and its resolved lifecycle."""
    domain = Registry(DOMAIN_PORT).create(domain_name)
    checked_in = POLICY_DIR / domain.name / POLICIES_FILE
    compiled = compile_domain(domain, AgentgatewayPolicyCompiler()).files[POLICIES_FILE]
    assert checked_in.read_text("utf-8") == compiled, "stale: run `make policy` first"
    return yaml.safe_load(checked_in.read_text("utf-8")), resolve_domain(domain)


def _signer(resolved: ResolvedLifecycle, key_dir: Path) -> Signer:
    engine_roles = frozenset(
        name for name, role in resolved.policy.roles.items() if role.kind is RoleKind.ENGINE
    )
    return Signer(key_dir, engine_roles)


def _serve_stubs(stack: ExitStack, resolved: ResolvedLifecycle) -> dict[str, dict[str, str]]:
    """A stub per catalog target for each of ``RUNS``: run -> target -> URL the gateway dials."""
    targets = sorted({tool.target for tool in resolved.policy.catalog})
    endpoints: dict[str, dict[str, str]] = {}
    for run in RUNS:
        endpoints[run] = {}
        for target in targets:
            tools = [t.tool for t in resolved.policy.catalog if t.target == target]
            url = stack.enter_context(
                serve_asgi(
                    catalog_stub(run, target, tools).streamable_http_app(
                        streamable_http_path="/mcp", host="0.0.0.0"
                    ),
                    name=f"{target} stub for {run}",
                    host="0.0.0.0",  # the gateway container dials in
                )
            )
            endpoints[run][target] = _container_url(url)
    return endpoints


def _serve_shared(stack: ExitStack) -> str:
    url = stack.enter_context(
        serve_asgi(
            catalog_stub("shared", SHARED_TARGET, [SHARED_TOOL.tool]).streamable_http_app(
                streamable_http_path="/mcp", host="0.0.0.0"
            ),
            name="shared stub",
            host="0.0.0.0",
        )
    )
    return _container_url(url)


def _start_gateway(
    stack: ExitStack,
    image: str,
    work: Path,
    config: Json,
    files: dict[str, str],
    *,
    env: dict[str, str] | None = None,
    llm: bool = False,
) -> tuple[str, httpx2.Client]:
    """Run agentgateway on ``config`` with ``files`` beside it; its MCP base URL and a client.

    With ``llm`` the LLM listener's port (4000) is published too
    (:func:`_llm_base` finds it).
    """
    (work / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    for name, text in files.items():
        (work / name).write_text(text)
    # The gateway runs as its own user (65532): on a Linux host it must be
    # able to enter the directory, which pytest creates as 0700.
    work.chmod(0o755)
    for name in ("config.yaml", *files):
        (work / name).chmod(0o644)
    extra: list[str] = []
    for name, value in sorted((env or {}).items()):
        extra += ["--env", f"{name}={value}"]
    if llm:
        extra += ["--publish", "127.0.0.1::4000"]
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
        *extra,
        image,
    )
    stack.callback(_docker, "rm", "--force", container)
    _CONTAINERS[work] = container
    http = stack.enter_context(httpx2.Client(timeout=20))
    _wait_ready(http, container)
    return f"http://127.0.0.1:{_published(container, 3000)}", http


@pytest.fixture(scope="module", params=DOMAINS)
def gw(
    request: pytest.FixtureRequest, gateway_image: str, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Gateway]:
    domain_name: str = request.param
    policies, resolved = _checked_in_policy(domain_name)
    signer = _signer(resolved, tmp_path_factory.mktemp(f"keys-{domain_name}"))
    with ExitStack() as stack:
        endpoints = _serve_stubs(stack, resolved)
        # A run whose memory target is down (nothing listens on the port):
        # its other targets are run-a's stubs.
        endpoints[DOWN_RUN] = {**endpoints[RUNS[0]], MEMORY_TARGET: _unreachable_url()}
        config = gateway_config(policies, endpoints, _serve_shared(stack))
        work = tmp_path_factory.mktemp(f"policy-{domain_name}")
        base, http = _start_gateway(
            stack, gateway_image, work, config, {"jwks.json": signer.jwks()}
        )
        yield Gateway(domain_name, resolved, signer, base, http)


def _unreachable_url() -> str:
    """An MCP URL on a host port nothing listens on, as the gateway dials it."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://{HOST_ALIAS}:{port}/mcp"


_CONTAINERS: dict[Path, str] = {}
"""Each started gateway's container, by its work directory."""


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
    return bool(answer == served_answer(run_id, tool))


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


def test_only_the_catalog_and_engine_roles_may_use_the_shared_endpoint(gw: Gateway) -> None:
    """Plan 4.3: the engine's outbox delivers on ``/mcp``, so engine roles may use it too."""
    catalog = gw.session(gw.signer.token(CATALOG_ROLE, "run-a"), "/mcp")
    assert catalog.list_tools() == {wire(SHARED_TOOL)}
    assert _refused_by_role(catalog.call(wire(SHARED_TOOL)))
    engine_roles = 0
    for name, role in sorted(gw.policy.roles.items()):
        token = gw.signer.token(name, "run-a")
        status = Session(gw.http, gw.base + "/mcp", token).initialize().status
        if role.kind is RoleKind.ENGINE:
            engine_roles += 1
            assert status == 200, name
            # Only the shared targets are there, and only what the role holds:
            # none of a run's tool servers, so not its control-plane tools.
            engine = gw.session(token, "/mcp")
            assert engine.list_tools() == set(), name
            assert _refused_by_role(engine.call(wire(SHARED_TOOL))), name
        else:
            assert status == 403, name
    assert engine_roles == 1


def test_a_target_that_is_down_fails_only_its_own_calls(gw: Gateway) -> None:
    """Plan 4.4, settling 4.3's open problem: with memory-service down, a run's
    endpoint still initializes, lists the role's other tools and serves them;
    only the memory call fails. With agentgateway's default (failClosed) the
    whole endpoint answered HTTP 500 (record 0042)."""
    recallers = sorted(
        name
        for name, role in gw.policy.roles.items()
        if role.kind is RoleKind.AGENT and RECALL_MEMORY in role.tools
    )
    assert recallers, "an agent role holds memory/recall_memory"
    role = recallers[0]
    session = gw.open(role, DOWN_RUN)
    others = {t for t in gw.policy.visible_tools(role) if t.target != MEMORY_TARGET}
    assert session.list_tools() == {wire(t) for t in others}
    recall = session.call(wire(RECALL_MEMORY))
    assert recall.status != 200 or recall.error is not None or recall.result.get("isError")
    tool = sorted(others, key=str)[0]
    assert _served(session.call(wire(tool)), gw, tool), tool
    # The same role on a run whose memory is up lists and reaches it.
    up = gw.open(role)
    assert wire(RECALL_MEMORY) in up.list_tools()
    assert _served(up.call(wire(RECALL_MEMORY)), gw, RECALL_MEMORY)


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


# ----- the security suite's token checks (plan 2.6) -------------------------------------


def _initialize_status(gw: Gateway, token: str, run_id: str = "run-a") -> int:
    return Session(gw.http, f"{gw.base}/runs/{run_id}/mcp", token).initialize().status


def test_a_bad_token_gets_401_before_any_mcp_handling(gw: Gateway) -> None:
    role = next(r for r in gw.policy.roles.values() if r.kind is RoleKind.AGENT and r.tools)
    stranger = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = int(time.time())
    good = gw.signer.forge(role.name)
    header, payload, signature = good.split(".")
    claims = json.loads(jwt.utils.base64url_decode(payload))
    claims["role"] = next(r for r in gw.policy.roles.values() if r.kind is RoleKind.ENGINE).name
    tampered = ".".join(
        [header, jwt.utils.base64url_encode(json.dumps(claims).encode()).decode(), signature]
    )
    bad = {
        "expired": gw.signer.forge(role.name, iat=now - 1200, nbf=now - 1200, exp=now - 600),
        "not yet valid": gw.signer.forge(role.name, nbf=now + 600, exp=now + 1200),
        "no expiry": gw.signer.forge(role.name, exp=None),
        "wrong audience": gw.signer.forge(role.name, aud=["llm-gateway"]),
        "no audience": gw.signer.forge(role.name, aud=None),
        "wrong issuer": gw.signer.forge(role.name, iss="https://elsewhere:8443"),
        "bad signature": gw.signer.forge(role.name, key=stranger),
        "unpublished kid": gw.signer.forge(role.name, key=stranger, kid="not-published"),
        "tampered payload": tampered,
        "unsigned": gw.signer.forge(role.name, algorithm="none"),
    }
    # The same hand-signed token with good claims is served, so each 401 is the
    # one claim's doing.
    assert _initialize_status(gw, good) == 200
    assert {name: _initialize_status(gw, token) for name, token in bad.items()} == dict.fromkeys(
        bad, 401
    )


def test_the_gateway_allows_60_seconds_of_clock_skew(gw: Gateway) -> None:
    """Measured on v1.8.1: ``exp`` and ``nbf`` are checked with the ``jsonwebtoken``
    crate's default 60 s leeway, which ``jwtAuth`` cannot change. A token is taken
    until a minute after it expires (decision record 0036). Pinned here so a
    gateway upgrade that changes it is noticed."""
    role = next(r for r in gw.policy.roles.values() if r.kind is RoleKind.AGENT and r.tools)
    now = int(time.time())
    statuses = {
        "50 s past exp": _initialize_status(gw, gw.signer.forge(role.name, exp=now - 50)),
        "70 s past exp": _initialize_status(gw, gw.signer.forge(role.name, exp=now - 70)),
        "nbf in 50 s": _initialize_status(gw, gw.signer.forge(role.name, nbf=now + 50)),
        "nbf in 70 s": _initialize_status(gw, gw.signer.forge(role.name, nbf=now + 70)),
    }
    assert statuses == {
        "50 s past exp": 200,
        "70 s past exp": 401,
        "nbf in 50 s": 200,
        "nbf in 70 s": 401,
    }


def test_a_tool_tools_list_did_not_advertise_is_refused(gw: Gateway) -> None:
    for role in sorted(gw.policy.roles.values(), key=lambda r: r.name):
        session = gw.open(role.name)
        listed = session.list_tools()
        targets = sorted({t.target for t in gw.policy.catalog})
        unlisted = [f"{target}_not_a_tool" for target in targets]
        unlisted += sorted(wire(t) for t in gw.policy.catalog if wire(t) not in listed)[:5]
        for name in unlisted:
            assert name not in listed
            assert _refused_by_role(gw.open(role.name).call(name)), (role.name, name)


def _observe_real(gw: Gateway, cases: list[AuthorizationCase]) -> Observation:
    """The case table through the real gateway: a fresh visit for every call, so no
    tool-call budget runs out mid-table."""
    grants = sorted({case.grant for case in cases}, key=str)

    def listing(grant: Grant) -> frozenset[QualifiedTool]:
        names = gw.open(grant.role, deny=grant.deny_claim()).list_tools()
        return frozenset(
            QualifiedTool(target=n.split("_", 1)[0], tool=n.split("_", 1)[1]) for n in names
        )

    def verdict(case: AuthorizationCase) -> Verdict:
        reply = gw.open(case.grant.role, deny=case.grant.deny_claim()).call(wire(case.tool))
        if _served(reply, gw, case.tool):
            return Verdict.SERVED
        assert _refused_by_role(reply), f"{case}: HTTP {reply.status} {reply.text[:200]}"
        return Verdict.REFUSED

    with ThreadPoolExecutor(max_workers=8) as pool:
        listed = dict(zip(grants, pool.map(listing, grants), strict=True))
        verdicts = dict(zip(cases, pool.map(verdict, cases), strict=True))
    return Observation(listed, verdicts)


def test_the_fake_gateway_agrees_with_the_real_one(gw: Gateway) -> None:
    """Plan 2.6: on the cases the fake models (roles, deny, engine-only tools, an
    unadvertised tool), the fake gateway and agentgateway see the same."""
    assert all("_" not in t.target for t in gw.policy.catalog), "target names split on '_'"
    cases = authorization_cases(gw.policy)
    real = _observe_real(gw, cases)
    fake = asyncio.run(observe_fake(gw.policy, cases))
    assert real.differences(fake) == []
    assert expected_observation(gw.policy, cases).differences(real) == []


# ----- token refresh against the gateway's record (plan 2.6) -----------------------------

REFRESH_DOMAIN = "example"
ACCESS_LOG_KEY = secrets.token_hex(32)


@dataclass
class EngineGateway:
    """The real gateway exporting its access log to the engine's real run API, in process.

    From 3.3 its LLM listener is on too (``llm``), with the deployed
    configuration's token check, the domain's compiled LLM policy and the
    compiled cost catalog, in front of the mock provider (``mock``).
    """

    gateway: Gateway
    tokens: VisitTokens
    call_log: AccessLogCallLog
    engine: str
    llm: str
    mock: MockLlm
    container: str

    def open_visit(
        self,
        role: str,
        *,
        budgets: Budgets,
        deadline_in: float | None = None,
        models: frozenset[str] = frozenset(),
    ) -> tuple[str, str]:
        """Open a visit as the engine does; its ``sub`` and first token."""
        sub = f"run-a/phase-{uuid.uuid4().hex[:8]}"
        deadline = None
        if deadline_in is not None:
            deadline = self.tokens.clock() + timedelta(seconds=deadline_in)
        issued = asyncio.run(
            self.tokens.open(
                run_id="run-a",
                sub=sub,
                role=role,
                deny=frozenset(),
                mem_scope=None,
                deadline=deadline,
                budgets=budgets,
                models=models,
            )
        )
        return sub, issued.token.get_secret_value()

    def refresh(self, token: str) -> httpx2.Response:
        return self.gateway.http.post(
            f"{self.engine}/tokens/refresh", headers={"authorization": f"Bearer {token}"}
        )

    def wait_for_records(self, sub: str, count: int, timeout: float = 30.0) -> None:
        """Until the gateway's export has brought ``count`` records of ``sub`` to the engine."""
        deadline = time.monotonic() + timeout
        while len(asyncio.run(self.call_log.records(sub))) < count:
            assert time.monotonic() < deadline, f"the gateway exported no {count} records of {sub}"
            time.sleep(0.2)


def _access_log_policy(engine_port: int) -> Json:
    """The stack's access-log block (infra/agentgateway/config.yaml), exporting to the
    in-process engine over plain HTTP with the same key check."""
    deployed = yaml.safe_load((GATEWAY_BUILD / "config.yaml").read_text("utf-8"))
    access_log = deployed["frontendPolicies"]["accessLog"]
    access_log["otlp"] = {
        "host": f"{HOST_ALIAS}:{engine_port}",
        "protocol": "http",
        "path": "/v1/logs",
        "policies": {"backendAuth": {"key": {"value": {"file": "/gateway/access-log.key"}}}},
    }
    return {"accessLog": access_log}


LLM_MOCK_KEY = "policy-suite-anthropic-key"
LLM_MOCK_OPENAI_KEY = "policy-suite-openai-key"
TYPESAFE_MODEL = "jev-1.16.0"


def _llm_config(mock_url: str, llm_policies: Json) -> Json:
    """The deployed LLM listener (infra/agentgateway/config.yaml) on plain HTTP, its
    jwtAuth against the JWKS file, and the mock upstream for both wire protocols."""
    deployed = yaml.safe_load((GATEWAY_BUILD / "config.yaml").read_text("utf-8"))
    policies = deployed["llm"]["policies"]
    policies["jwtAuth"]["jwks"] = {"file": "/gateway/jwks.json"}
    assert policies["jwtAuth"]["issuer"] == ISSUER
    policies.update(llm_policies)
    upstream = {"baseUrl": mock_url}
    return {
        "gateways": "llm",
        "policies": policies,
        "models": [
            {
                "name": "claude-*",
                "provider": "anthropic",
                "params": {**upstream, "apiKey": "$ANTHROPIC_API_KEY"},
            },
            {
                "name": "anthropic/*",
                "provider": "openai",
                "params": {**upstream, "apiKey": "$OPENAI_API_KEY"},
            },
            {
                "name": TYPESAFE_MODEL,
                "provider": "typesafe",
                "params": {**upstream, "apiKey": "$OPENAI_API_KEY"},
            },
        ],
    }


@pytest.fixture(scope="module")
def engine_gw(
    gateway_image: str, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[EngineGateway]:
    policies, resolved = _checked_in_policy(REFRESH_DOMAIN)
    signer = _signer(resolved, tmp_path_factory.mktemp("keys-refresh"))
    work = tmp_path_factory.mktemp("refresh")
    key_file = tmp_path_factory.mktemp("engine") / "access-log.key"
    key_file.write_text(ACCESS_LOG_KEY)
    call_log = AccessLogCallLog(tmp_path_factory.mktemp("call-log") / "calls.jsonl")
    tokens = VisitTokens(signer.issuer, call_log)
    app = build_app(
        None,
        issuer=signer.issuer,
        tokens=tokens,
        access_log=access_log_receiver(str(key_file), call_log),
    )
    llm_policies = yaml.safe_load(
        (POLICY_DIR / REFRESH_DOMAIN / LLM_POLICIES_FILE).read_text("utf-8")
    )
    mock = MockLlm(api_key=LLM_MOCK_KEY, openai_api_key=LLM_MOCK_OPENAI_KEY)
    with ExitStack() as stack:
        stack.callback(call_log.close)
        engine = stack.enter_context(serve_asgi(app, name="engine run API", host="0.0.0.0"))
        provider = stack.enter_context(
            serve_asgi(provider_app(mock), name="mock provider", host="0.0.0.0")
        )
        config = gateway_config(policies, _serve_stubs(stack, resolved), _serve_shared(stack))
        config["frontendPolicies"] = _access_log_policy(int(engine.rsplit(":", 1)[1]))
        config["config"]["modelCatalog"] = [{"file": f"/gateway/{COST_CATALOG_FILE}"}]
        config["gateways"]["llm"] = {"port": 4000}
        config["llm"] = _llm_config(
            f"http://{HOST_ALIAS}:{provider.rsplit(':', 1)[1]}/v1", llm_policies
        )
        base, http = _start_gateway(
            stack,
            gateway_image,
            work,
            config,
            {
                "jwks.json": signer.jwks(),
                "access-log.key": ACCESS_LOG_KEY,
                COST_CATALOG_FILE: (POLICY_DIR / COST_CATALOG_FILE).read_text("utf-8"),
            },
            env={"ANTHROPIC_API_KEY": LLM_MOCK_KEY, "OPENAI_API_KEY": LLM_MOCK_OPENAI_KEY},
            llm=True,
        )
        container = _CONTAINERS[work]
        llm = f"http://127.0.0.1:{_published(container, 4000)}"
        gateway = Gateway(REFRESH_DOMAIN, resolved, signer, base, http)
        yield EngineGateway(gateway, tokens, call_log, engine, llm, mock, container)


def _collect_tool(eg: EngineGateway) -> tuple[str, QualifiedTool]:
    role = next(r for r in eg.gateway.policy.roles.values() if r.kind is RoleKind.AGENT and r.tools)
    return role.name, min(role.tools, key=str)


def test_a_refresh_within_budget_renews_a_token_the_gateway_takes(engine_gw: EngineGateway) -> None:
    role, tool = _collect_tool(engine_gw)
    sub, token = engine_gw.open_visit(role, budgets=Budgets(tool_calls=3))
    assert _served(engine_gw.gateway.session(token).call(wire(tool)), engine_gw.gateway, tool)
    engine_gw.wait_for_records(sub, 1)
    renewed = engine_gw.refresh(token)
    assert renewed.status_code == 200, renewed.text
    fresh = renewed.json()["token"]
    assert fresh != token
    assert _served(engine_gw.gateway.session(fresh).call(wire(tool)), engine_gw.gateway, tool)


def test_a_refresh_after_the_gateway_recorded_the_budget_is_refused(
    engine_gw: EngineGateway,
) -> None:
    role, tool = _collect_tool(engine_gw)
    sub, token = engine_gw.open_visit(role, budgets=Budgets(tool_calls=2))
    session = engine_gw.gateway.session(token)
    for _ in range(2):
        assert _served(session.call(wire(tool)), engine_gw.gateway, tool)
    # The engine learns of the calls only from the gateway's access log.
    engine_gw.wait_for_records(sub, 2)
    refused = engine_gw.refresh(token)
    assert refused.status_code == 403, refused.text
    assert refused.json()["reason"] == "budget_spent"
    assert refused.json()["dimension"] == "tool_calls"


def test_a_refresh_after_the_deadline_is_refused(engine_gw: EngineGateway) -> None:
    role, tool = _collect_tool(engine_gw)
    _, token = engine_gw.open_visit(role, budgets=Budgets(), deadline_in=3)
    session = engine_gw.gateway.session(token)
    assert _served(session.call(wire(tool)), engine_gw.gateway, tool)
    time.sleep(4)
    # The token never outlives the deadline (record 0011), so the engine
    # refuses it as expired. The gateway takes it for its 60 s leeway more
    # (test_the_gateway_allows_60_seconds_of_clock_skew); the visit fence
    # refuses it once the engine has closed the visit.
    refused = engine_gw.refresh(token)
    assert refused.status_code == 401, refused.text


def test_a_finished_visits_token_is_never_renewed(engine_gw: EngineGateway) -> None:
    role, tool = _collect_tool(engine_gw)
    sub, token = engine_gw.open_visit(role, budgets=Budgets(tool_calls=5))
    engine_gw.tokens.close(sub)
    refused = engine_gw.refresh(token)
    assert refused.status_code == 403, refused.text
    assert refused.json()["reason"] == "visit_closed"
    # Until it expires the gateway still takes it: a JWT carries no visit
    # state. The tool server's visit fence is what refuses it (the compose
    # layer's security tests show that through the deployed stack).
    assert _served(engine_gw.gateway.session(token).call(wire(tool)), engine_gw.gateway, tool)


# ----- the LLM listener (plan 3.3) ---------------------------------------------------


HAIKU = "claude-haiku-5-5"


def _ask(eg: EngineGateway, token: str | None, model: str = HAIKU) -> httpx2.Response:
    """One Anthropic Messages call to the LLM listener with ``token`` as the caller's."""
    headers = {"content-type": "application/json", "anthropic-version": "2023-06-01"}
    if token is not None:
        headers["authorization"] = f"Bearer {token}"
    body = {"model": model, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
    return eg.gateway.http.post(f"{eg.llm}/v1/messages", headers=headers, json=body)


def _agent_role(eg: EngineGateway) -> str:
    return _collect_tool(eg)[0]


def _script(eg: EngineGateway, *turns: MockTurn) -> None:
    eg.mock.load(MockScript(turns=turns or tuple(MockTurn(text="ok") for _ in range(50))))


def test_the_llm_listener_needs_the_engines_token_for_its_audience(
    engine_gw: EngineGateway,
) -> None:
    """No token, an MCP-only token (the engine's), an expired one and a forged one get 401."""
    _script(engine_gw)
    signer = engine_gw.gateway.signer
    engine_only = signer.forge("x", aud=list(ENGINE_AUDIENCE), models=[HAIKU])
    expired = signer.forge("x", exp=int(time.time()) - 120, models=[HAIKU])
    forged = signer.forge(
        "x", key=rsa.generate_private_key(public_exponent=65537, key_size=2048), models=[HAIKU]
    )
    for token in (None, engine_only, expired, forged):
        reply = _ask(engine_gw, token)
        assert reply.status_code == 401, reply.text
    assert engine_gw.mock.state().calls == (), "no refused call reached the provider"


def test_a_phase_token_calls_only_the_model_its_claim_names(engine_gw: EngineGateway) -> None:
    _script(engine_gw)
    role = _agent_role(engine_gw)
    _, token = engine_gw.open_visit(role, budgets=Budgets(), models=frozenset({HAIKU}))
    served = _ask(engine_gw, token)
    assert served.status_code == 200, served.text
    # Another catalog model, and a token minted with no models, are refused.
    assert _ask(engine_gw, token, model="claude-sonnet-5-6").status_code == 403
    _, bare = engine_gw.open_visit(role, budgets=Budgets())
    assert _ask(engine_gw, bare).status_code == 403
    (call,) = engine_gw.mock.state().calls
    # The provider sees the gateway's key, never the caller's token.
    assert call.had_provider_key and not call.had_caller_token


def test_the_decisions_route_needs_a_token_naming_the_decision_model(
    engine_gw: EngineGateway,
) -> None:
    role = _agent_role(engine_gw)
    body = {"model": TYPESAFE_MODEL, "input": "x", "questions": []}
    url = f"{engine_gw.llm}/v1/decisions"
    assert engine_gw.gateway.http.post(url, json=body).status_code == 401
    _, chat_only = engine_gw.open_visit(role, budgets=Budgets(), models=frozenset({HAIKU}))
    refused = engine_gw.gateway.http.post(
        url, json=body, headers={"authorization": f"Bearer {chat_only}"}
    )
    assert refused.status_code == 403
    _, decider = engine_gw.open_visit(role, budgets=Budgets(), models=frozenset({TYPESAFE_MODEL}))
    passed = engine_gw.gateway.http.post(
        url, json=body, headers={"authorization": f"Bearer {decider}"}
    )
    # Past the token check; the mock serves no TypeSafe route, so the upstream answers 404.
    assert passed.status_code not in (401, 403), passed.text


def test_a_visit_gets_its_model_call_limit_and_the_refusal_is_the_gateways_own(
    engine_gw: EngineGateway,
) -> None:
    """The example's phases allow 30 turns: the 31st model call on one ``sub`` is
    the gateway's 429, which the worker's client tells from a provider's."""
    from governor_core.model_bridge import HttpReply

    _script(engine_gw)
    role = _agent_role(engine_gw)
    limit = yaml.safe_load((POLICY_DIR / REFRESH_DOMAIN / LLM_POLICIES_FILE).read_text("utf-8"))
    allowed = limit["localRateLimit"][0]["maxTokens"]
    _, token = engine_gw.open_visit(role, budgets=Budgets(), models=frozenset({HAIKU}))
    for _ in range(allowed):
        assert _ask(engine_gw, token).status_code == 200
    refused = _ask(engine_gw, token)
    reply = HttpReply(
        status=refused.status_code, content=refused.content, headers=dict(refused.headers)
    )
    assert AGENTGATEWAY_MODEL_LIMIT.matches(reply), (
        refused.status_code,
        refused.text,
        refused.headers,
    )
    # Another visit has its own limit.
    _, other = engine_gw.open_visit(role, budgets=Budgets(), models=frozenset({HAIKU}))
    assert _ask(engine_gw, other).status_code == 200
    # A provider's 429 passes through, and is not the gateway's refusal.
    _script(
        engine_gw,
        MockTurn(error=MockError(status=429, kind="rate_limit_error", message="slow down")),
    )
    _, third = engine_gw.open_visit(role, budgets=Budgets(), models=frozenset({HAIKU}))
    provider = _ask(engine_gw, third)
    assert provider.status_code == 429
    passed = HttpReply(status=429, content=provider.content, headers=dict(provider.headers))
    assert not AGENTGATEWAY_MODEL_LIMIT.matches(passed)


def test_the_gateway_meters_every_chat_model_at_the_core_catalogs_price(
    engine_gw: EngineGateway,
) -> None:
    """The compiled cost catalog (plan 3.3): for every chat model the default catalog
    lists, a short and a long-context call cost what the core's catalog says, as the
    gateway's access log brings it to the engine's call log."""
    from decimal import Decimal

    from governor_core.model_catalog import ModelKind, default_model_catalog
    from governor_core.types.cost import Usage

    catalog = default_model_catalog()
    role = _agent_role(engine_gw)
    usages = (
        Usage(input_tokens=1000, output_tokens=200),
        Usage(input_tokens=150_000, output_tokens=1000),
    )
    expected: dict[str, tuple[str, Decimal]] = {}
    for entry in (m for m in catalog.models if m.kind is ModelKind.CHAT):
        for usage in usages:
            _script(
                engine_gw,
                MockTurn(
                    text="ok", input_tokens=usage.input_tokens, output_tokens=usage.output_tokens
                ),
            )
            sub, token = engine_gw.open_visit(role, budgets=Budgets(), models=frozenset({entry.id}))
            if GATEWAY_PROVIDERS[entry.provider] == "openai":
                reply = engine_gw.gateway.http.post(
                    f"{engine_gw.llm}/v1/chat/completions",
                    headers={"authorization": f"Bearer {token}"},
                    json={"model": entry.id, "messages": [{"role": "user", "content": "hi"}]},
                )
            else:
                reply = _ask(engine_gw, token, model=entry.id)
            assert reply.status_code == 200, (entry.id, reply.text)
            expected[sub] = (entry.id, entry.cost_usd(usage))
    wrong = {}
    for sub, (model, price) in expected.items():
        engine_gw.wait_for_records(sub, 1)
        (record,) = asyncio.run(engine_gw.call_log.records(sub))
        if (record.model, record.cost.usd) != (model, price):
            wrong[sub] = (record.model, str(record.cost.usd), model, str(price))
    assert wrong == {}


def test_model_calls_reach_the_engines_call_log_and_bind_the_refresh(
    engine_gw: EngineGateway,
) -> None:
    """The gateway's record of a visit's model calls, with the cost it metered, reaches
    the engine's call log, so the refresh check covers model spend (plan 3.3)."""
    from decimal import Decimal

    from governor_core.ports.call_log import CallKind, CallStatus

    _script(
        engine_gw, *(MockTurn(text="ok", input_tokens=1000, output_tokens=100) for _ in range(3))
    )
    role = _agent_role(engine_gw)
    sub, token = engine_gw.open_visit(role, budgets=Budgets(turns=2), models=frozenset({HAIKU}))
    assert _ask(engine_gw, token).status_code == 200
    assert _ask(engine_gw, token).status_code == 200
    assert _ask(engine_gw, token, model="claude-sonnet-5-6").status_code == 403
    engine_gw.wait_for_records(sub, 3)
    records = asyncio.run(engine_gw.call_log.records(sub))
    models = [r for r in records if r.kind is CallKind.MODEL]
    assert [r.status for r in models] == [CallStatus.OK, CallStatus.OK, CallStatus.DENIED]
    assert all(r.role == role for r in models)
    assert models[0].model == HAIKU
    assert models[0].cost.usd == Decimal("0.00015")  # 1000 x 0.10 + 100 x 0.50, per million
    # Two turns were the visit's budget, and the gateway recorded three model calls.
    refused = engine_gw.refresh(token)
    assert refused.status_code == 403, refused.text
    assert refused.json() == {"reason": "budget_spent", "dimension": "turns"} | {
        k: v for k, v in refused.json().items() if k not in ("reason", "dimension")
    }
