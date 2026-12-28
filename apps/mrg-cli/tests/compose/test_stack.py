"""The compose layer (plan 1.7, section 6): whole runs through the real stack.

Run with ``make stack-up MRG_DOMAIN=<domain>`` then ``make stack-test
MRG_DOMAIN=<domain>``; skipped unless ``MRG_COMPOSE=1``. Each test drives
``mrg`` itself (the entry point a person uses) against the engine over HTTPS,
with the mock provider answering from a scenario script. What runs for
real: the engine, its Docker launcher and run store, the tool server's own
container (launched per run), agentgateway's MCP and LLM listeners, the
agent-worker with the reference runtime and the ``llm-anthropic`` adapter,
and Phoenix. What is mocked: only the model, by the mock provider on both
wire protocols (plan 3.6). What this does not prove: a
live model (2.6) and the gateway's enforcement (Phase 2).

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
SERVICES = (
    "agentgateway",
    "agent-worker",
    "engine",
    "mem0",
    "memory-service",
    "mock-llm",
    "phoenix",
)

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


# Run inside the engine's container, which holds the signing keys and shares
# memory-service's network (plan 4.1): it mints tokens as the engine does and
# calls memory-service directly over HTTPS, as the gateway will once 2.3
# registers it as a target. What runs for real: the service's image, its
# certificate, its JWKS fetch from the engine, Presidio and the store volume.
_PROBE_PRELUDE = """
import asyncio, json, ssl, sys
from datetime import timedelta
from pathlib import Path
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from governor_core.engine.tokens import ENGINE_AUDIENCE, PHASE_AUDIENCE, engine_subject
from governor_core.ports.credentials import TokenRequest
from governor_identity_local import LocalCredentialIssuer, RotationPolicy

run, scope, other = sys.argv[1], sys.argv[2], sys.argv[3]
# A policy that never rotates: the probe only signs with the key the engine
# already has, and never writes to the engine's key volume.
issuer = LocalCredentialIssuer(Path("/keys"), issuer="https://engine:8443", policy=RotationPolicy(
    rotate_every=timedelta(days=36500), publish_ahead=timedelta(minutes=10),
    max_token_ttl=timedelta(hours=13)))

async def mint(sub, mem_scope, audience):
    request = TokenRequest(run_id=run, sub=sub, role="probe", mem_scope=mem_scope,
                           audience=audience, ttl=timedelta(minutes=2))
    return (await issuer.mint(request)).token.get_secret_value()

async def call(token, name, args):
    ctx = ssl.create_default_context(cafile="/certs/ca/ca.crt")
    headers = {"authorization": "Bearer " + token} if token else {}
    async with httpx2.AsyncClient(verify=ctx, headers=headers, trust_env=False) as http:
        if token is None:
            response = await http.post("https://memory-service:8443/mcp", json={})
            return response.status_code
        async with Client(streamable_http_client("https://memory-service:8443/mcp",
                                                 http_client=http)) as client:
            return (await client.call_tool(name, args)).structured_content
"""

_MEMORY_PROBE = (
    _PROBE_PRELUDE
    + """
async def main():
    engine = await mint(engine_subject(run), scope, ENGINE_AUDIENCE)
    phase = await mint(run + "/phase-0", scope, PHASE_AUDIENCE)
    elsewhere = await mint(run + "/phase-1", other, PHASE_AUDIENCE)
    out = {
        "written": await call(engine, "remember", {
            "content": "Maria Garcia (maria.garcia@example.com) says age uses '?' for nulls.",
            "kind": "lesson", "evidence": {"phone": "+1 415-555-0132"},
            "idempotency_key": run + "/Collect/1"}),
        "agent_write": await call(phase, "remember", {
            "content": "x", "kind": "lesson", "idempotency_key": run + "/Collect/2"}),
        "recalled": await call(phase, "recall_memory", {"query": "age nulls"}),
        "elsewhere": await call(elsewhere, "recall_memory", {"query": "age nulls"}),
        "no_token": await call(None, "", {}),
    }
    print(json.dumps(out))

asyncio.run(main())
"""
)


def test_memory_service_scopes_redacts_and_stores_in_its_container() -> None:
    run_id = f"mem-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    scope, other = f"example:{run_id}", f"example:{run_id}-other"
    engine = f"{STACK}-engine-1"
    out = json.loads(_docker("exec", engine, "python", "-c", _MEMORY_PROBE, run_id, scope, other))
    assert out["written"]["redactions"] == 2, out
    assert out["agent_write"]["refusal_code"] == "forbidden"
    [item] = out["recalled"]["items"]
    assert "Maria" not in item["content"] and "example.com" not in item["content"]
    assert "<PERSON>" in item["content"] and "<EMAIL_ADDRESS>" in item["content"]
    assert item["evidence"] == {"phone": "<PHONE_NUMBER>"}
    assert out["elsewhere"]["items"] == []
    assert out["no_token"] == 401
    # What reached the volume is redacted and in the token's scope.
    stored = _docker("exec", f"{STACK}-memory-service-1", "cat", "/memory/items.jsonl")
    mine = [json.loads(line) for line in stored.splitlines() if run_id in line]
    assert [m["item"]["scope"] for m in mine] == [scope]
    assert "maria" not in stored.casefold() and "555-0132" not in stored


# Mem0 (plan 4.5): memory-service writes every item to Mem0 as well. Run in
# memory-service's container, which alone reaches the Mem0 server: the adapter
# searches Mem0 directly, so the test sees what Mem0 holds.
_MEM0_SEARCH = """
import asyncio, json, sys
import httpx2
from governor_core.ports.memory import MemoryQuery
from governor_memory_mem0 import Mem0MemoryStore

async def main():
    http = httpx2.AsyncClient(verify="/certs/ca/ca.crt", trust_env=False, timeout=30)
    store = Mem0MemoryStore("https://mem0:8443", http)
    hits = await store.search(MemoryQuery(scope=sys.argv[1], text=sys.argv[2], k=10))
    print(json.dumps([h.item.model_dump(mode="json") for h in hits]))

asyncio.run(main())
"""

# One write and one recall through memory-service, from the engine's container.
_REMEMBER_PROBE = (
    _PROBE_PRELUDE
    + """
async def main():
    content, key, query = sys.argv[4], sys.argv[5], sys.argv[6]
    engine = await mint(engine_subject(run), scope, ENGINE_AUDIENCE)
    phase = await mint(run + "/phase-0", scope, PHASE_AUDIENCE)
    written = await call(engine, "remember", {
        "content": content, "kind": "lesson", "idempotency_key": run + "/" + key})
    recalled = await call(phase, "recall_memory", {"query": query})
    print(json.dumps({"written": written, "recalled": recalled}))

asyncio.run(main())
"""
)


def _in_mem0(scope: str, text: str) -> list[Json]:
    found = _docker("exec", f"{STACK}-memory-service-1", "python", "-c", _MEM0_SEARCH, scope, text)
    return list(json.loads(found))


def _remember(run_id: str, scope: str, content: str, key: str, query: str) -> Json:
    engine = f"{STACK}-engine-1"
    args = (run_id, scope, f"{scope}-other", content, key, query)
    return json.loads(_docker("exec", engine, "python", "-c", _REMEMBER_PROBE, *args))


def _wait_healthy(container: str, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = _docker("inspect", "--format", "{{.State.Health.Status}}", container).strip()
        if status == "healthy":
            return
        time.sleep(1)
    raise AssertionError(f"{container} was not healthy after {timeout:g}s")


def test_memory_reaches_mem0_redacted() -> None:
    run_id = f"mem0-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    scope = f"example:{run_id}"
    content = "Ask Maria Garcia (maria.garcia@example.com): income has outliers above 1e6."
    out = _remember(run_id, scope, content, "Collect/1", "income outliers")
    assert not out["written"].get("refusal_code"), out
    [stored] = _in_mem0(scope, "income outliers")
    assert stored["idempotency_key"] == f"{run_id}/Collect/1"
    assert "Maria" not in stored["content"] and "<PERSON>" in stored["content"]
    # Nothing Mem0 keeps on its volume (Qdrant's files, its history) has the name.
    raw = subprocess.run(
        ["docker", "exec", f"{STACK}-mem0-1", "grep", "-rqi", "maria", "/data"],
        capture_output=True,
        timeout=60,
    )
    assert raw.returncode == 1, raw


def test_memory_works_with_mem0_stopped_and_mem0_catches_up() -> None:
    """The phase's exit criterion (plan 4.5): the run's memory still works with
    Mem0 stopped. A write while Mem0 is down is an error (the engine's outbox
    keeps it), the filesystem store still has it and recall still finds it; once
    Mem0 is back, memory-service's one-time copy at start-up brings it over."""
    run_id = f"mem0-down-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    scope = f"example:{run_id}"
    mem0, service = f"{STACK}-mem0-1", f"{STACK}-memory-service-1"
    _docker("stop", mem0)
    try:
        out = _remember(run_id, scope, "age uses '?' for nulls", "EDA/1", "age nulls")
        assert out["written"]["refusal_code"] == "memory_unavailable", out
        [item] = out["recalled"]["items"]
        assert item["content"] == "age uses '?' for nulls"
    finally:
        _docker("start", mem0)
        _wait_healthy(mem0)
    assert _in_mem0(scope, "age nulls") == []
    _docker("restart", service)
    _wait_healthy(service)
    deadline = time.monotonic() + 60
    while not (copied := _in_mem0(scope, "age nulls")) and time.monotonic() < deadline:
        time.sleep(1)
    assert [c["idempotency_key"] for c in copied] == [f"{run_id}/EDA/1"]
    # The outbox's retry now completes the write, without a second copy in Mem0.
    again = _remember(run_id, scope, "age uses '?' for nulls", "EDA/1", "age nulls")
    assert not again["written"].get("refusal_code"), again
    assert len(_in_mem0(scope, "age nulls")) == 1


def _check_model_calls(turns: int) -> None:
    state = _http(f"{MOCK}/_mock/state")
    assert state["remaining"] == 0
    assert len(state["calls"]) == turns
    # The gateway attached the provider key to every call; the worker sent none.
    assert all(c["had_provider_key"] and not c["had_caller_token"] for c in state["calls"])
    assert all(c["status"] == 200 for c in state["calls"])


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
    _check_cleaned_up(run_id)

    code, out = _mrg("results", run_id, "--output", str(tmp_path))
    assert code == 0, out
    summary = json.loads((tmp_path / run_id / "records" / "summary.json").read_text())
    assert summary["termination_reason"] == "terminal_success"
    assert (tmp_path / run_id / "records" / "audit.jsonl").exists()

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
    _check_cleaned_up(run_id)

    code, out = _mrg("results", run_id, "--output", str(tmp_path))
    assert code == 0, out
    summary = json.loads((tmp_path / run_id / "records" / "summary.json").read_text())
    assert summary["termination_reason"] == "terminal_success"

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
    memory = f"{STACK}-memory-service-1"
    memory_ip = _addresses(memory)[f"{STACK}_memory"]
    mem0 = f"{STACK}-mem0-1"
    mem0_ip = _addresses(mem0)[f"{STACK}_mem0-store"]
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
        # memory-service (plan 4.1): the gateway reaches it, and it reaches the
        # engine's JWKS. The worker and the tool server cannot reach it, and it
        # has no route to a gateway listener, the provider or the internet.
        (gateway, memory_ip, 8443, True),
        (memory, _addresses(engine)[f"{STACK}_memory"], 8443, True),
        (worker, memory_ip, 8443, False),
        (tool, memory_ip, 8443, False),
        (mock, memory_ip, 8443, False),
        (phoenix, memory_ip, 8443, False),
        *((memory, ip, port, False) for ip in gateway_ips.values() for port in GATEWAY_PORTS),
        (memory, _addresses(mock)[f"{STACK}_provider"], 8443, False),
        (memory, *INTERNET, False),
        # The Mem0 server (plan 4.5): memory-service reaches it, nothing else
        # does, and it reaches nothing.
        (memory, mem0_ip, 8443, True),
        *(
            (source, mem0_ip, 8443, False)
            for source in (gateway, worker, engine, tool, mock, phoenix)
        ),
        (mem0, memory_ip, 8443, False),
        (mem0, _addresses(engine)[f"{STACK}_control"], 8443, False),
        *((mem0, ip, port, False) for ip in gateway_ips.values() for port in GATEWAY_PORTS),
        (mem0, _addresses(mock)[f"{STACK}_provider"], 8443, False),
        (mem0, *INTERNET, False),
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
    # memory-service is only on its own network and Mem0's, both internal, and
    # Mem0's network holds only the two of them.
    assert sorted(_addresses(memory)) == sorted([f"{STACK}_memory", f"{STACK}_mem0-store"])
    assert list(_addresses(mem0)) == [f"{STACK}_mem0-store"]
    mem0_net = json.loads(_docker("network", "inspect", f"{STACK}_mem0-store"))[0]
    assert mem0_net["Internal"] is True
    assert sorted(c["Name"] for c in mem0_net["Containers"].values()) == sorted([memory, mem0])
    memory_net = json.loads(_docker("network", "inspect", f"{STACK}_memory"))[0]
    assert memory_net["Internal"] is True
    assert sorted(c["Name"] for c in memory_net["Containers"].values()) == sorted(
        [engine, gateway, memory]
    )
    for container in (gateway, worker, engine, mock, phoenix, tool, memory, mem0):
        mounts = json.loads(_docker("inspect", "--format", "{{json .Mounts}}", container))
        has_admin = any(str(m.get("Name", "")).endswith("_gateway-admin") for m in mounts)
        assert has_admin is (container in (gateway, engine)), container
    telemetry = json.loads(_docker("network", "inspect", f"{STACK}_telemetry"))[0]
    members = sorted(c["Name"] for c in telemetry["Containers"].values())
    assert members == sorted([engine, phoenix, worker])
