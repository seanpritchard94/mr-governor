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
"""

from __future__ import annotations

import io
import json
import os
import ssl
import subprocess
import time
import urllib.error
import urllib.request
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


def _load_script(name: str) -> None:
    state = _http(f"{MOCK}/_mock/script", method="PUT", body=(SCENARIOS / name).read_bytes())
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
        status = _docker("inspect", "--format", "{{.State.Health.Status}}", f"mrg-{service}-1")
        assert status.strip() == "healthy", service


def test_the_worker_holds_no_provider_key() -> None:
    env = json.loads(_docker("inspect", "--format", "{{json .Config.Env}}", "mrg-agent-worker-1"))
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
    out = _docker("exec", "mrg-agent-worker-1", "python", "-c", _WIRE_PROBE)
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
