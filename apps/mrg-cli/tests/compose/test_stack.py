"""The compose layer (plan 1.7, section 6): whole runs through the real stack.

Run with ``make stack-up MRG_DOMAIN=<domain>`` then ``make stack-test
MRG_DOMAIN=<domain>``; skipped unless ``MRG_COMPOSE=1``. Each test drives
``mrg`` itself (the entry point a person uses) against the engine over HTTPS,
with the mock provider answering from a scenario script. What runs for
real: the engine, its Docker launcher and run store, the tool server's own
container (launched per run), agentgateway's MCP and LLM listeners, the
agent-worker with the reference runtime and the ``llm-anthropic`` adapter,
and Phoenix. What is mocked: only the model. What this does not prove: a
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

    Every span of the run shares the run span's trace (plan 3.4): the
    engine's run and phase spans, the worker's model and tool spans, and the
    gateway's spans. Traces are found by the run id on any of their spans.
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
    assert not {name for name in names if "API_KEY" in name or "ANTHROPIC" in name}
    values = " ".join(item.partition("=")[2] for item in env)
    assert os.environ.get("MRG_PROVIDER_KEY", "mock-provider-key") not in values


def _check_model_calls(turns: int) -> None:
    state = _http(f"{MOCK}/_mock/state")
    assert state["remaining"] == 0
    assert len(state["calls"]) == turns
    # The gateway attached the provider key to every call; the worker sent none.
    assert all(c["had_api_key"] and not c["had_bearer"] for c in state["calls"])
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
    _check_nesting(spans, phases={"phase.Collect", "phase.Write"})


def _check_nesting(spans: list[Json], *, phases: set[str]) -> None:
    """Worker and gateway spans nest under the engine's phase spans (plan 3.4, M3 exit)."""
    by_id = {s["context"]["span_id"]: s for s in spans}

    def phase_of(span: Json) -> str | None:
        while span is not None:
            if span["name"] in phases:
                return str(span["name"])
            span = by_id.get(span.get("parent_id") or "")
        return None

    worker_tools = [
        s for s in spans if s["span_kind"] == "TOOL" and "governor.tool.target" in s["attributes"]
    ]
    worker_llm = [s for s in spans if s["name"] == "model.complete"]
    gateway_tools = [s for s in spans if s["name"].startswith("tools/call ")]
    gateway_llm = [s for s in spans if s["name"] == "POST /v1/messages"]
    for group in (worker_tools, worker_llm, gateway_llm):
        assert group, "every kind of span arrived"
        assert all(phase_of(s) is not None for s in group), [s["name"] for s in group]
    # The gateway's span for each agent tool call is a descendant of the worker's tool span.
    agent_calls = [s for s in gateway_tools if phase_of(s) is not None and _under(s, by_id, "TOOL")]
    assert len(agent_calls) >= len(worker_tools)


def _under(span: Json, by_id: dict[str, Json], kind: str) -> bool:
    parent = by_id.get(span.get("parent_id") or "")
    while parent is not None:
        if parent["span_kind"] == kind and "governor.tool.target" in parent["attributes"]:
            return True
        parent = by_id.get(parent.get("parent_id") or "")
    return False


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
    phases = ("EDA", "Cleaning", "FeatureEngineering", "Modeling", "Tuning", "Evaluation")
    _check_nesting(spans, phases={f"phase.{p}" for p in phases})
