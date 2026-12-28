"""The compose layer (plan 1.7, section 6): whole runs through the real stack.

Run with ``make stack-up MRG_DOMAIN=<domain>`` then ``make stack-test
MRG_DOMAIN=<domain>``; skipped unless ``MRG_COMPOSE=1``. Each test drives
``mrg`` itself (the entry point a person uses) against the engine over HTTPS,
with the mock provider answering from a scenario script. What runs for
real: the engine, its Docker launcher and run store, the tool server's own
container (launched per run), agentgateway's MCP and LLM listeners, the
agent-worker with the reference runtime and the ``llm-anthropic`` adapter,
and Phoenix. What is mocked: only the model, by the mock provider on both
wire protocols (plan 3.6). What this does not prove: a live model (2.6).

From 2.3 the gateway enforces: every run here also shows that the agent is
offered only its phase's tools (never an engine-only one), that the
launcher's two-token readiness probe passed, and that the gateway's access
log reached the engine. The negative token cases are 2.6's suite.

From 6.6 every run here also shows that the tools agentgateway lists are
exactly the ones the stack's pinned catalog approved from each image's
offline listing, and a tampered catalog stops a run at preflight.

The network tests (plan 2.5) hold a run open, by delaying the mock's first
answer, and try every path the networks must deny from inside the
containers' own network namespaces, plus the paths they must allow.
"""

from __future__ import annotations

import io
import json
import os
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from governor_core.engine import resolve_domain
from governor_core.gates import FINISH_TOOL
from governor_core.policy.model import RoleKind
from governor_core.policy.pinned import PinnedCatalog, PinnedTarget
from governor_core.ports.domain import DOMAIN_PORT
from governor_core.registry import Registry
from governor_core.types.tools import ToolSpec
from governor_mrg_cli.cli import CliSettings, run

pytestmark = [
    pytest.mark.compose,
    pytest.mark.skipif(os.environ.get("MRG_COMPOSE") != "1", reason="needs the compose stack"),
]

ROOT = Path(__file__).parents[4]
SCENARIOS = Path(__file__).parent / "scenarios"
DOMAIN = os.environ.get("MRG_DOMAIN", "example")
CA_FILE = ROOT / "infra" / "certs" / "out" / "ca.crt"
ENGINE = f"https://localhost:{os.environ.get('MRG_ENGINE_PORT', '8443')}"
MOCK = f"http://127.0.0.1:{os.environ.get('MRG_MOCK_LLM_CONTROL_PORT', '18080')}"
PHOENIX = f"https://127.0.0.1:{os.environ.get('PHOENIX_HOST_PORT', '6006')}"
STACK = os.environ.get("MRG_STACK", "mrg")
SERVICES = ("agentgateway", "agent-worker", "engine", "mock-llm", "phoenix")

# Any: JSON read back from the mock, Phoenix and docker inspect, checked field by field.
type Json = Any


def _http(url: str, *, method: str = "GET", body: bytes | None = None) -> Json:
    context = ssl.create_default_context(cafile=str(CA_FILE)) if url.startswith("https") else None
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context)
    )
    request = urllib.request.Request(url, data=body, method=method)
    with opener.open(request, timeout=30) as response:
        return json.loads(response.read())


def _docker(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], check=True, capture_output=True, text=True, timeout=60
    ).stdout


def _mrg(*argv: str) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    settings = CliSettings(engine_url=ENGINE, ca_file=str(CA_FILE))
    code = run(argv, out=out, err=err, settings=settings)
    return code, out.getvalue() + err.getvalue()


def _load_script(name: str, *, delay_first: float = 0.0) -> None:
    """Load a scenario's script into the mock, its first answer held back ``delay_first`` s."""
    script = json.loads((SCENARIOS / name).read_text())
    if delay_first:
        script["turns"][0]["delay_seconds"] = delay_first
    state = _http(f"{MOCK}/_mock/script", method="PUT", body=json.dumps(script).encode())
    assert state["calls"] == []


def _spans(run_id: str, wanted: set[str], timeout: float = 60.0) -> list[Json]:
    """The run's spans in Phoenix, once every name in ``wanted`` has arrived.

    The engine's run and phase spans share the run span's trace; the worker's
    tool spans start their own traces (until Phase 3 propagates the context)
    and carry the run id as an attribute.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            data = _http(f"{PHOENIX}/v1/projects/governor/spans?limit=1000")["data"]
        except urllib.error.HTTPError as exc:
            # A fresh Phoenix makes the project when its first span arrives.
            if exc.code != 404:
                raise
            data = []
        traces = {
            s["context"]["trace_id"]
            for s in data
            if s.get("attributes", {}).get("governor.workflow_id") == run_id
        }
        mine = [s for s in data if s["context"]["trace_id"] in traces]
        if wanted <= {s["name"] for s in mine} or time.monotonic() > deadline:
            return mine
        time.sleep(2)


def _run_id(prefix: str) -> str:
    """A unique run id as long as the core allows (128 characters), so the stack
    proves a launched tool server's alias fits DNS for any run id (review queue, 1.8)."""
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-".ljust(128, "x")


def test_every_service_is_healthy() -> None:
    for service in SERVICES:
        status = _docker("inspect", "--format", "{{.State.Health.Status}}", f"{STACK}-{service}-1")
        assert status.strip() == "healthy", service


def test_the_worker_holds_no_provider_key() -> None:
    env = json.loads(
        _docker("inspect", "--format", "{{json .Config.Env}}", f"{STACK}-agent-worker-1")
    )
    names = {item.partition("=")[0] for item in env}
    assert not {
        name for name in names if "API_KEY" in name or "ANTHROPIC" in name or "OPENAI" in name
    }
    values = " ".join(item.partition("=")[2] for item in env)
    assert os.environ.get("MRG_PROVIDER_KEY", "mock-provider-key") not in values
    assert os.environ.get("MRG_OPENAI_PROVIDER_KEY", "mock-openai-provider-key") not in values


# Run inside the agent-worker's container, which reaches the gateway's LLM
# listener over HTTPS: one call per wire protocol, plus a Chat Completions
# call for a Claude model, which the gateway translates to Anthropic's
# Messages API for the provider. No credential is sent: the gateway adds the
# provider key (3.3 makes the listener require the phase token).
_WIRE_PROBE = """
import json, ssl, urllib.request
ctx = ssl.create_default_context(cafile="/certs/ca/ca.crt")
def post(path, body):
    request = urllib.request.Request(
        "https://agentgateway:4443" + path, data=json.dumps(body).encode(), method="POST",
        headers={"content-type": "application/json", "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(request, context=ctx, timeout=30) as response:
        return json.loads(response.read())
ask = [{"role": "user", "content": "go"}]
messages = post("/v1/messages", {"model": "claude-haiku-4-5", "max_tokens": 16, "messages": ask,
    "tools": [{"name": "notes__add_note", "input_schema": {"type": "object"}}]})
chat = post("/v1/chat/completions", {"model": "gpt-mock", "messages": ask, "tools": [
    {"type": "function", "function": {"name": "notes__add_note", "parameters": {"type": "object"}}}]})
translated = post("/v1/chat/completions", {"model": "claude-haiku-4-5", "messages": ask})
print(json.dumps([messages, chat, translated]))
"""


def test_both_wire_protocols_reach_the_mock_through_the_gateway() -> None:
    _load_script("wire-protocols.json")
    out = _docker("exec", f"{STACK}-agent-worker-1", "python", "-c", _WIRE_PROBE)
    messages, chat, translated = json.loads(out)
    assert messages["content"][1] == {
        "type": "tool_use",
        "id": messages["content"][1]["id"],
        "name": "notes__add_note",
        "input": {"fact": 0},
    }
    [tool_call] = chat["choices"][0]["message"]["tool_calls"]
    assert tool_call["function"]["name"] == "notes__add_note"
    assert json.loads(tool_call["function"]["arguments"]) == {"fact": 1}
    assert chat["choices"][0]["finish_reason"] == "tool_calls"
    assert translated["choices"][0]["message"]["content"] == "translated"
    state = _http(f"{MOCK}/_mock/state")
    assert [c["protocol"] for c in state["calls"]] == [
        "anthropic-messages",
        "openai-chat",
        "anthropic-messages",  # the gateway spoke Messages to the Claude route
    ]
    assert all(c["had_provider_key"] and not c["had_caller_token"] for c in state["calls"])
    assert state["remaining"] == 0


# Run inside the agent-worker's container, on a live run's endpoint (argv[1]):
# the MCP listener refuses a request with no token, or with one the engine did
# not sign, before any MCP handling. (A path with no endpoint is a 404 first.)
_TOKEN_PROBE = """
import json, ssl, sys, urllib.error, urllib.request
ctx = ssl.create_default_context(cafile="/certs/ca/ca.crt")
init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
out = {}
for name, auth in (("none", None), ("garbage", "Bearer not.a.token")):
    headers = {"content-type": "application/json", "accept": "application/json, text/event-stream"}
    if auth:
        headers["authorization"] = auth
    request = urllib.request.Request("https://agentgateway:3443" + sys.argv[1],
        data=json.dumps(init).encode(), method="POST", headers=headers)
    try:
        with urllib.request.urlopen(request, context=ctx, timeout=30) as response:
            out[name] = response.status
    except urllib.error.HTTPError as exc:
        out[name] = exc.code
print(json.dumps(out))
"""


def _check_tokens_required(run_id: str) -> None:
    path = f"/runs/{run_id}/mcp"
    out = _docker("exec", f"{STACK}-agent-worker-1", "python", "-c", _TOKEN_PROBE, path)
    assert json.loads(out) == {"none": 401, "garbage": 401}


def _check_model_calls(turns: int) -> None:
    state = _http(f"{MOCK}/_mock/state")
    assert state["remaining"] == 0
    assert len(state["calls"]) == turns
    # The gateway attached the provider key to every call; the worker sent none.
    assert all(c["had_provider_key"] and not c["had_caller_token"] for c in state["calls"])
    assert all(c["status"] == 200 for c in state["calls"])


def _offered_tool_names() -> tuple[set[str], set[str]]:
    """The tool names (unqualified) of the domain's agent roles and its engine-only ones."""
    policy = resolve_domain(Registry(DOMAIN_PORT).create(DOMAIN)).policy
    agent: set[str] = set()
    engine: set[str] = set()
    for role in policy.roles.values():
        names = {t.tool for t in role.tools}
        (engine if role.kind is RoleKind.ENGINE else agent).update(names)
    return agent, engine - agent


def _check_offered_tools() -> None:
    """The gateway filtered ``tools/list`` by role (plan 2.3): the model was offered
    agent tools only. Before 2.3 every call offered the engine-only ones too
    (review queue 1.7 item 8)."""
    agent, engine_only = _offered_tool_names()
    assert engine_only, "the domain has engine-only tools"
    state = _http(f"{MOCK}/_mock/state")
    for call in state["calls"]:
        offered = {name for name in call["tools"] if name != FINISH_TOOL}
        leaked = {n for n in offered if any(n.endswith(f"_{tool}") for tool in engine_only)}
        assert not leaked, f"engine-only tools offered to the agent: {sorted(leaked)}"
        unknown = {n for n in offered if not any(n.endswith(f"_{tool}") for tool in agent)}
        assert not unknown, f"tools offered outside every agent role: {sorted(unknown)}"


def _check_access_log_reached_the_engine(timeout: float = 30.0) -> None:
    """The gateway exported its access log to the engine, which recorded the tool calls."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        logs = subprocess.run(
            ["docker", "logs", f"{STACK}-engine-1"], capture_output=True, text=True, check=True
        )
        if "tool calls from the gateway's access log" in logs.stdout + logs.stderr:
            return
        time.sleep(1.0)
    raise AssertionError("the engine recorded no tool call from the gateway's access log")


def _check_audit(path: Path) -> None:
    """The audit log's tool calls come from the gateway (plan 2.4), and the worker's
    events match them: nothing omitted, nothing invented."""
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    gateway = [e for e in entries if e["kind"] == "gateway_call"]
    assert gateway, "the audit log holds no gateway call record"
    assert all(e["source"] == "gateway" and e["verified"] is True for e in gateway)
    assert any(e["sub"].endswith("/engine") for e in gateway), "no engine call recorded"
    assert any("/phase-" in e["sub"] for e in gateway), "no phase visit's call recorded"
    worker = [e for e in entries if e["kind"] == "tool_called"]
    assert worker and all(e["verified"] is False for e in worker)
    assert all(e.get("gateway_match") is True for e in worker if e["reached_gateway"])
    (summary,) = [e for e in entries if e["kind"] == "audit_reconciliation"]
    assert (summary["omitted"], summary["invented"], summary["settled"]) == (0, 0, True), summary
    assert summary["gateway_calls"] >= summary["worker_calls"] > 0


def _check_cleaned_up(run_id: str) -> None:
    left = _docker("ps", "-a", "--filter", f"label=dev.mr-governor.run-id={run_id}", "-q")
    assert left.strip() == ""


@pytest.mark.skipif(DOMAIN != "example", reason="the stack serves another domain")
def test_an_example_run_passes_through_compose(tmp_path: Path) -> None:
    _load_script("example.json")
    run_id = _run_id("example")
    launch = {"topic": "Tides", "facts": ["The moon pulls the sea.", "Tides come twice a day."]}
    code, out = _mrg(
        "submit", "--run-id", run_id, "--launch", json.dumps(launch), "--no-resume", "--follow"
    )
    assert code == 0, out
    assert f"run {run_id}: terminal_success" in out
    assert '"reached_target": true' in out
    _check_model_calls(turns=6)
    _check_offered_tools()
    _check_access_log_reached_the_engine()
    _check_cleaned_up(run_id)

    code, out = _mrg("results", run_id, "--output", str(tmp_path))
    assert code == 0, out
    summary = json.loads((tmp_path / run_id / "records" / "summary.json").read_text())
    assert summary["termination_reason"] == "terminal_success"
    _check_audit(tmp_path / run_id / "records" / "audit.jsonl")

    spans = _spans(run_id, {"governor.workflow", "phase.Collect", "phase.Write", "add_note"})
    names = {s["name"] for s in spans}
    assert {"governor.workflow", "phase.Collect", "phase.Write"} <= names  # engine spans
    assert {"list_facts", "add_note", "write_draft", "score_draft"} <= names  # worker spans


@pytest.mark.skipif(DOMAIN != "data-science", reason="the stack serves another domain")
def test_a_data_science_run_passes_through_compose(tmp_path: Path) -> None:
    _load_script("data-science.json")
    run_id = _run_id("ds")
    code, out = _mrg(
        "submit",
        "--run-id",
        run_id,
        "--launch",
        json.dumps({"data_path": "/datasets/sample-classification"}),
        "--param",
        "target_col=churned",
        "--no-resume",
        "--follow",
    )
    assert code == 0, out
    assert f"run {run_id}: terminal_success" in out
    for phase in ("EDA", "Cleaning", "FeatureEngineering", "Modeling", "Tuning", "Evaluation"):
        assert f"{phase} -> success" in out
    _check_model_calls(turns=12)
    _check_offered_tools()
    _check_access_log_reached_the_engine()
    _check_cleaned_up(run_id)

    code, out = _mrg("results", run_id, "--output", str(tmp_path))
    assert code == 0, out
    summary = json.loads((tmp_path / run_id / "records" / "summary.json").read_text())
    assert summary["termination_reason"] == "terminal_success"
    _check_audit(tmp_path / run_id / "records" / "audit.jsonl")

    spans = _spans(run_id, {"governor.workflow", "grid_search", "phase.Evaluation"})
    by_name = {s["name"]: s for s in spans}
    assert {"governor.workflow", "phase.EDA", "phase.Tuning", "get_stats"} <= set(by_name)
    # grid_search is a job tool: its span records the polled final result, the
    # line the tuning-cv-holdout-gap judge parses, not the job handle.
    output = str(by_name["grid_search"]["attributes"].get("output.value", ""))
    assert "Test balanced_accuracy:" in output
    assert "CV mean:" in output
    assert "job_id" not in output


# ----- network isolation (plan 2.5) ---------------------------------------------------

# Its static busybox has nc. The probe shares the network namespace of the
# container it probes from, so it sees exactly the routes that container has.
PROBE_IMAGE = f"mr-governor/agentgateway:{os.environ.get('MRG_TAG', 'dev')}"
GATEWAY_PORTS = (3443, 4443, 15000, 15020, 15021)
"""The gateway's MCP and LLM listeners, and the admin, metrics and readiness ports."""
INTERNET = ("1.1.1.1", 443)
HOLD_SECONDS = 45.0


def _reachable(source: str, address: str, port: int) -> bool:
    """Whether ``source`` can open a TCP connection to ``address:port``."""
    probe = subprocess.run(
        [
            "docker", "run", "--rm", "--network", f"container:{source}",
            "--entrypoint", "/usr/local/bin/busybox", PROBE_IMAGE,
            "nc", "-z", "-w", "3", address, str(port),
        ],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    return probe.returncode == 0


def _addresses(container: str) -> dict[str, str]:
    """The container's IPv4 address on each of its networks, by network name."""
    networks = json.loads(
        _docker("inspect", "--format", "{{json .NetworkSettings.Networks}}", container)
    )
    return {name: n["IPAddress"] for name, n in networks.items() if n["IPAddress"]}


def _held_run() -> tuple[str, list[str]]:
    """Start a run whose first model call waits, and return its id and ``mrg`` argv."""
    name = "example.json" if DOMAIN == "example" else "data-science.json"
    _load_script(name, delay_first=HOLD_SECONDS)
    run_id = _run_id("net")
    if DOMAIN == "example":
        launch = {"topic": "Tides", "facts": ["The moon pulls the sea.", "Tides come twice a day."]}
        extra: list[str] = []
    else:
        launch = {"data_path": "/datasets/sample-classification"}
        extra = ["--param", "target_col=churned"]
    argv = ["submit", "--run-id", run_id, "--launch", json.dumps(launch), *extra]
    return run_id, [*argv, "--no-resume", "--follow"]


def _tool_server(run_id: str, timeout: float = 60.0) -> str:
    """The name of the run's tool-server container, once it is healthy (listening)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        names = _docker(
            "ps",
            "--filter",
            f"label=dev.mr-governor.run-id={run_id}",
            "--filter",
            "health=healthy",
            "--format",
            "{{.Names}}",
        ).split()
        if names:
            return names[0]
        time.sleep(0.5)
    raise AssertionError(f"run {run_id} had no healthy tool server after {timeout:g}s")


def test_the_networks_deny_every_path_but_the_gateways() -> None:
    run_id, argv = _held_run()
    outcome: list[tuple[int, str]] = []
    thread = threading.Thread(target=lambda: outcome.append(_mrg(*argv)))
    thread.start()
    try:
        tool = _tool_server(run_id)
        _check_isolation(tool)
        _check_tokens_required(run_id)
    finally:
        thread.join(timeout=HOLD_SECONDS + 300)
    # The gateway still reaches the tool server: the run went through it.
    assert outcome and outcome[0][0] == 0, outcome
    assert f"run {run_id}: terminal_success" in outcome[0][1]
    _check_cleaned_up(run_id)
    assert _docker("network", "ls", "--filter", f"name={tool}", "-q").strip() == ""


def _check_isolation(tool: str) -> None:
    gateway, worker, engine = (f"{STACK}-{s}-1" for s in ("agentgateway", "agent-worker", "engine"))
    mock, phoenix = f"{STACK}-mock-llm-1", f"{STACK}-phoenix-1"
    gateway_ips = _addresses(gateway)
    control_ip = gateway_ips[f"{STACK}_control"]
    tool_ips = _addresses(tool)

    # The tool server is on a network of its own, which only it and the gateway
    # join, with no route out; and it publishes nothing on the host.
    assert list(tool_ips) == [tool]
    network = json.loads(_docker("network", "inspect", tool))[0]
    assert network["Internal"] is True
    assert sorted(c["Name"] for c in network["Containers"].values()) == sorted([gateway, tool])
    assert json.loads(_docker("inspect", "--format", "{{json .NetworkSettings.Ports}}", tool)) in (
        {},
        {"8443/tcp": None},
    )
    tool_ip = tool_ips[tool]

    # (source, address, port, whether it must connect)
    paths: list[tuple[str, str, int, bool]] = [
        # Allowed: the gateway to the tool server, the worker to the gateway's
        # MCP and LLM listeners, the engine and Phoenix.
        (gateway, tool_ip, 8443, True),
        (worker, control_ip, 3443, True),
        (worker, control_ip, 4443, True),
        (worker, _addresses(engine)[f"{STACK}_control"], 8443, True),
        (worker, _addresses(phoenix)[f"{STACK}_telemetry"], 6006, True),
        # A direct connection to the tool server, from every other service.
        (worker, tool_ip, 8443, False),
        (engine, tool_ip, 8443, False),
        (mock, tool_ip, 8443, False),
        (phoenix, tool_ip, 8443, False),
        # The worker: no admin, metrics or readiness port, no provider, no internet.
        *(
            (worker, ip, port, False)
            for ip in gateway_ips.values()
            for port in (15000, 15020, 15021)
        ),
        (worker, _addresses(mock)[f"{STACK}_provider"], 8443, False),
        (worker, *INTERNET, False),
        # The tool server: nothing on any of the gateway's addresses (not the
        # admin API, not the LLM listener), no other service, no internet.
        *((tool, ip, port, False) for ip in gateway_ips.values() for port in GATEWAY_PORTS),
        (tool, _addresses(engine)[f"{STACK}_control"], 8443, False),
        (tool, _addresses(phoenix)[f"{STACK}_telemetry"], 6006, False),
        (tool, _addresses(mock)[f"{STACK}_provider"], 8443, False),
        (tool, *INTERNET, False),
    ]
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda p: _reachable(p[0], p[1], p[2]), paths))
    wrong = [
        f"{source} -> {address}:{port} {'refused' if want else 'connected'}"
        for (source, address, port, want), got in zip(paths, results, strict=True)
        if got != want
    ]
    assert wrong == []

    # The admin API is a Unix socket: only the gateway and the engine mount its
    # volume, and only the span exporters join the telemetry network.
    for container in (gateway, worker, engine, mock, phoenix, tool):
        mounts = json.loads(_docker("inspect", "--format", "{{json .Mounts}}", container))
        has_admin = any(str(m.get("Name", "")).endswith("_gateway-admin") for m in mounts)
        assert has_admin is (container in (gateway, engine)), container
    telemetry = json.loads(_docker("network", "inspect", f"{STACK}_telemetry"))[0]
    members = sorted(c["Name"] for c in telemetry["Containers"].values())
    assert members == sorted([engine, phoenix, worker])


# ----- the pinned tool catalog (plan 6.6) -------------------------------------

CATALOG = ROOT / "infra" / "compose" / "catalog" / STACK / "catalog.json"
LAUNCH = {
    "example": {"topic": "Tides", "facts": ["The moon pulls the sea."]},
    "data-science": {"data_path": "/datasets/sample-classification"},
}


def _write_catalog(catalog: PinnedCatalog) -> None:
    """Replace the stack's catalog as ``mrg catalog approve`` does: atomically."""
    staged = CATALOG.with_name(".catalog.json.test")
    staged.write_text(catalog.model_dump_json(indent=2) + "\n", "utf-8")
    os.replace(staged, CATALOG)


def test_a_changed_tool_description_fails_preflight() -> None:
    """The Phase 6 exit, through the real gateway: the engine compares the live listing
    with the catalog, so a description that differs from the approved one stops the run
    before any visit. The run before and after (on the restored catalog) succeeds only if
    the offline listing approval made matches what agentgateway lists."""
    approved = PinnedCatalog.model_validate_json(CATALOG.read_bytes())
    target = Registry(DOMAIN_PORT).create(DOMAIN).engine_profile().tool_servers[0]
    entry = approved.targets[target]
    tools = {
        t.name: ToolSpec(
            name=t.name,
            description=t.description,
            input_schema=t.input_schema,
            output_schema=t.output_schema,
        )
        for t in entry.tools
    }
    name = sorted(tools)[0]
    tools[name] = tools[name].model_copy(update={"description": tools[name].description + " !"})
    tampered = approved.updated(
        {
            target: PinnedTarget.pin(
                tools,
                source=entry.source,
                trust=entry.trust,
                approved_at=entry.approved_at,
                image=entry.image,
            )
        }
    )
    run_id = _run_id("catalog")
    try:
        _write_catalog(tampered)
        code, out = _mrg(
            "submit", "--run-id", run_id, "--launch", json.dumps(LAUNCH[DOMAIN]),
            "--no-resume", "--follow",
        )  # fmt: skip
    finally:
        _write_catalog(approved)
    assert code == 1, out
    assert f"run {run_id}: failed" in out
    assert "CatalogDriftError" in out and f"{target}/{name} (changed)" in out
    assert "visit 0" not in out
    _check_cleaned_up(run_id)


def test_live_approval_refuses_without_a_shared_endpoint() -> None:
    """``mrg catalog approve --live`` through the engine: the stack sets no shared
    endpoint yet, so the engine refuses rather than answering an empty listing that
    would drop every live target, and the catalog is untouched."""
    before = CATALOG.read_bytes()
    code, out = _mrg("catalog", "approve", "--catalog", str(CATALOG), "--live")
    assert code == 2, out
    assert "HTTP 503" in out and "GOVERNOR_GATEWAY_MCP_URL" in out
    assert CATALOG.read_bytes() == before
