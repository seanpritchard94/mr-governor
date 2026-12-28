"""The live smoke test (plan 2.6): one run on a real model, through the compose stack.

Run with ``make live-smoke`` (README.md, "Live smoke test"), which brings the
stack up with ``infra/compose/live.override.yaml`` for each domain and runs
this module against it; skipped unless ``MRG_LIVE=1``. The gateway's LLM
listener sends ``claude-*`` models to Anthropic with the key it alone holds;
the stack's model is ``claude-haiku-5-5``, the cheapest catalog model. This
test process holds no key (``make live-test`` drops ``ANTHROPIC_API_KEY``
from its environment), and checks that the worker holds none either.

- example: the example domain's topic, through Collect and Write;
- data-science: the Titanic data (``infra/compose/datasets/titanic``, as in
  GOVERNOR's runs), target ``Survived``, through the whole lifecycle.

Cost is metered from the gateway: every model call's token usage in its
access log (``gen_ai.usage.*``), priced by the core's model catalog, the
only price list. A watchdog cancels the run if the metered cost passes
``MRG_LIVE_MAX_USD`` (default 0.75 per run). Each run's report (the
runtime, tokens, cost, model calls, turns, tool errors, rejected triggers,
outcome, and how the run's spans nest in Phoenix) is printed and written to
``MRG_LIVE_REPORT_DIR`` when set, one file per run, for the spend ledger, the
pull request and the runtime comparison (plan 7.4, record 0024). The stack's
worker must run the runtime ``MRG_RUNTIME`` names.
The run must also show the boundary held on a real model: the audit's tool
calls come from the gateway and reconcile with the worker's events, every
model call went through the gateway on the stack's model, and the mock
provider saw none. (That the model is offered only its phase's tools is
checked on every compose run against the mock, which records them.)
"""

from __future__ import annotations

import io
import json
import os
import ssl
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from governor_core.engine.run import CANCELLED, FAILED, TERMINAL_SUCCESS
from governor_core.model_catalog import default_model_catalog
from governor_core.telemetry import PHASE, RUN_ID, PhaseAttr
from governor_core.types.cost import Usage
from governor_mrg_cli.cli import CliSettings, run

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("MRG_LIVE") != "1", reason="needs the live stack"),
]

ROOT = Path(__file__).parents[4]
DOMAIN = os.environ.get("MRG_DOMAIN", "example")
CA_FILE = ROOT / "infra" / "certs" / "out" / "ca.crt"
ENGINE = f"https://localhost:{os.environ.get('MRG_ENGINE_PORT', '8443')}"
MOCK = f"http://127.0.0.1:{os.environ.get('MRG_MOCK_LLM_CONTROL_PORT', '18080')}"
STACK = os.environ.get("MRG_STACK", "mrg")
MODEL = os.environ.get("MRG_MODEL", "claude-haiku-5-5")
MAX_USD = Decimal(os.environ.get("MRG_LIVE_MAX_USD", "0.75"))
RUN_TIMEOUT = float(os.environ.get("MRG_LIVE_TIMEOUT_SECONDS", "2400"))
RUNTIME = os.environ.get("MRG_RUNTIME", "reference")
"""The runtime the stack's worker runs (``make live-up MRG_RUNTIME=...``)."""

# Any: JSON from the gateway's log, the engine and the mock, read field by field.
type Json = Any


def _mrg(*argv: str) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    settings = CliSettings(engine_url=ENGINE, ca_file=str(CA_FILE))
    code = run(argv, out=out, err=err, settings=settings)
    return code, out.getvalue() + err.getvalue()


def _docker(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], check=True, capture_output=True, text=True, timeout=120
    ).stdout


# ----- metering from the gateway's access log --------------------------------------


@dataclass
class Meter:
    """Model calls the gateway logged since ``since``, and their cost from the catalog."""

    since: str
    calls: list[Json] = field(default_factory=list)

    def read(self) -> None:
        done = subprocess.run(
            ["docker", "logs", "--since", self.since, f"{STACK}-agentgateway-1"],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        calls = []
        for line in (done.stdout + done.stderr).splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict) and "gen_ai.usage.input_tokens" in entry:
                calls.append(entry)
        self.calls = calls

    def usage(self) -> Usage:
        total = Usage()
        for call in self.calls:
            total = total + _usage_of(call)
        return total

    def cost_usd(self) -> Decimal:
        entry = default_model_catalog().require(MODEL)
        # Priced call by call: the long-context rate depends on each prompt's size.
        return sum((entry.cost_usd(_usage_of(c)) for c in self.calls), Decimal(0))

    def gateway_cost_usd(self) -> Decimal | None:
        """The gateway's own cost figure (its built-in catalog), where it priced the model."""
        costs = [
            Decimal(str(c["agw.ai.usage.cost.total"]))
            for c in self.calls
            if "agw.ai.usage.cost.total" in c
        ]
        return sum(costs, Decimal(0)) if costs else None


def _usage_of(call: Json) -> Usage:
    """One logged call's usage as the core counts it: the gateway's
    ``input_tokens`` includes the cache reads and writes, which ``Usage`` keeps apart."""
    cache_write = int(call.get("gen_ai.usage.cache_creation.input_tokens") or 0)
    cache_read = int(call.get("gen_ai.usage.cache_read.input_tokens") or 0)
    prompt = int(call.get("gen_ai.usage.input_tokens") or 0)
    return Usage(
        input_tokens=max(prompt - cache_write - cache_read, 0),
        output_tokens=int(call.get("gen_ai.usage.output_tokens") or 0),
        cache_write_tokens=cache_write,
        cache_read_tokens=cache_read,
    )


def _watch(meter: Meter, run_id: str, stop: threading.Event, tripped: list[Decimal]) -> None:
    """Cancel the run if its metered cost passes ``MAX_USD``."""
    while not stop.wait(15):
        meter.read()
        cost = meter.cost_usd()
        if cost > MAX_USD:
            tripped.append(cost)
            _mrg("cancel", run_id)
            return


# ----- checks ----------------------------------------------------------------------------


def _check_no_key_outside_the_gateway() -> None:
    assert "ANTHROPIC_API_KEY" not in os.environ, "the test process must not hold the key"
    for service in ("agent-worker", "engine", "mock-llm"):
        env = json.loads(
            _docker("inspect", "--format", "{{json .Config.Env}}", f"{STACK}-{service}-1")
        )
        names = {item.partition("=")[0] for item in env}
        assert "ANTHROPIC_API_KEY" not in names, service
    gateway = json.loads(
        _docker("inspect", "--format", "{{json .Config.Env}}", f"{STACK}-agentgateway-1")
    )
    key = next(i.partition("=")[2] for i in gateway if i.startswith("ANTHROPIC_API_KEY="))
    assert key and key != "mock-provider-key", "the gateway holds no live key"
    for service in ("agent-worker", "engine", "mock-llm"):
        env = _docker("inspect", "--format", "{{json .Config.Env}}", f"{STACK}-{service}-1")
        assert key not in env, service


def _check_runtime() -> None:
    """The stack's worker runs the runtime ``MRG_RUNTIME`` names (infra/compose)."""
    env = json.loads(
        _docker("inspect", "--format", "{{json .Config.Env}}", f"{STACK}-agent-worker-1")
    )
    settings = [e.split("=", 1)[1] for e in env if e.startswith("GOVERNOR_RUNTIME=")]
    kind = json.loads(settings[0])["kind"] if settings else "reference"
    assert kind == RUNTIME, f"the worker runs {kind!r}, MRG_RUNTIME is {RUNTIME!r}"


def _check_model_calls(meter: Meter) -> None:
    """The gateway logged every model call, each on the stack's model."""
    assert meter.calls, "the gateway logged no model call"
    models = {c.get("gen_ai.request.model") or c.get("agw.ai.original_model") for c in meter.calls}
    assert models == {MODEL}, models


def _audit_entries(path: Path) -> list[Json]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _reconciliation(entries: list[Json]) -> Json:
    (summary,) = [e for e in entries if e["kind"] == "audit_reconciliation"]
    return summary


def _check_audit(entries: list[Json]) -> None:
    gateway = [e for e in entries if e["kind"] == "gateway_call"]
    assert gateway and all(e["source"] == "gateway" for e in gateway)
    summary = _reconciliation(entries)
    assert (summary["omitted"], summary["invented"], summary["settled"]) == (0, 0, True), summary


def _fetch_records(run_id: str, out: Path, timeout: float = 90.0) -> Path:
    """The run's records tree, once its audit log is written.

    The run's result is visible before the engine has written the audit log:
    the audit first waits for the gateway's last access-log export (up to
    15 s, ``GOVERNOR_AUDIT_SETTLE_SECONDS``). ``mrg results`` exits non-zero
    for a run that did not succeed, but fetches its files anyway.
    """
    records = out / run_id / "records"
    deadline = time.monotonic() + timeout
    while True:
        _, text = _mrg("results", run_id, "--output", str(out))
        if (records / "audit.jsonl").is_file():
            return records
        assert time.monotonic() < deadline, f"no audit log for {run_id}: {text[-2000:]}"
        time.sleep(3)


def _mock_calls() -> int:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{MOCK}/_mock/state", timeout=30) as response:
        return len(json.loads(response.read())["calls"])


def _launch() -> tuple[str, list[str]]:
    if DOMAIN == "example":
        launch = {
            "topic": "Tides",
            "facts": [
                "The moon's gravity pulls the oceans toward it.",
                "Most coasts see two high tides a day.",
                "Spring tides come when the sun and moon line up.",
            ],
        }
        return json.dumps(launch), []
    return json.dumps({"data_path": "/datasets/titanic"}), ["--param", "target_col=Survived"]


def _visits(summary: Json) -> Json:
    """What the run's visits did, from the engine's summary (``PhaseOutcome`` per visit).

    Every visit, in order: a backtrack demotes the visits it prunes from
    ``committed`` to ``attempts``.
    """
    visits = sorted(
        [*(summary.get("attempts") or []), *(summary.get("committed") or [])],
        key=lambda v: v["ended_at"],
    )
    stats = [v["outcome"].get("stats") or {} for v in visits]
    return {
        "visits": len(visits),
        "path": [f"{v['phase']}:{v['trigger']}" for v in visits],
        "turns": sum(s.get("turns", 0) for s in stats),
        "tool_errors": sum(s.get("tool_errors", 0) for s in stats),
        "invalid_triggers": sum(s.get("invalid_triggers", 0) for s in stats),
        "exhausted": [v["outcome"]["exhausted"] for v in visits if v["outcome"].get("exhausted")],
        "exited_by": [v["outcome"]["exited_by"] for v in visits if v["outcome"].get("exited_by")],
        "overridden": sum(bool(v.get("transition_overridden")) for v in visits),
    }


def _phoenix_spans(run_id: str) -> list[Json]:
    """Every span in a trace that holds a span of ``run_id``, as Phoenix stores them."""
    port = os.environ.get("PHOENIX_HOST_PORT", "6006")
    context = ssl.create_default_context(cafile=str(CA_FILE))
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context)
    )
    data: list[Json] = []
    cursor = ""
    for _ in range(50):  # Phoenix serves at most 1000 spans a page.
        url = f"https://127.0.0.1:{port}/v1/projects/governor/spans?limit=1000{cursor}"
        with opener.open(url, timeout=60) as response:
            page = json.loads(response.read())
        data.extend(page["data"])
        if not page.get("next_cursor"):
            break
        cursor = f"&cursor={page['next_cursor']}"
    traces = {s["context"]["trace_id"] for s in data if s["attributes"].get(RUN_ID) == run_id}
    return [s for s in data if s["context"]["trace_id"] in traces]


def _trace(run_id: str) -> Json:
    """How the run's spans nest: one trace per run, and tool spans under their phase span.

    Reported, not asserted: the reference runtime's tool spans start their own
    traces until 3.4 (record 0024 compares the two runtimes on it).
    """
    deadline = time.monotonic() + 90
    try:
        # The engine exports the run span when the run ends: wait for it.
        spans = _phoenix_spans(run_id)
        while not any(s["name"] == "governor.workflow" for s in spans):
            if time.monotonic() > deadline:
                break
            time.sleep(3)
            spans = _phoenix_spans(run_id)
    except OSError as error:  # Phoenix is the stack's; a report without it still counts.
        return {"error": str(error)}
    ids = {s["context"]["span_id"]: s for s in spans}
    tools = [s for s in spans if s.get("span_kind") == "TOOL"]
    llm = [s for s in spans if s.get("span_kind") == "LLM"]

    def visit(span: Json) -> tuple[Json, Json]:
        return span["attributes"].get(PHASE), span["attributes"].get(PhaseAttr.VISIT)

    def under_its_phase(tool: Json) -> bool:
        parent = ids.get(tool.get("parent_id") or "")
        return (
            parent is not None
            and parent["name"].startswith("phase.")
            and parent["context"]["trace_id"] == tool["context"]["trace_id"]
            and visit(parent) == visit(tool)
        )

    nested = [t for t in tools if under_its_phase(t)]
    return {
        "run_span": any(s["name"] == "governor.workflow" for s in spans),
        "traces": len({s["context"]["trace_id"] for s in spans}),
        "spans": len(spans),
        "tool_spans": len(tools),
        "tool_spans_under_their_phase": len(nested),
        "llm_spans": len(llm),
    }


def _report(
    run_id: str,
    meter: Meter,
    summary: Json,
    seconds: float,
    audit: Json,
    cancelled_at: Decimal | None,
) -> Json:
    usage = meter.usage()
    report = {
        "domain": DOMAIN,
        "runtime": RUNTIME,
        "run_id": run_id,
        "model": MODEL,
        "outcome": summary["termination_reason"],
        # The watchdog's metered cost when it cancelled the run, if it did.
        "cancelled_at_usd": None if cancelled_at is None else str(cancelled_at),
        "backtracks": summary.get("backtracks"),
        "tool_calls": summary.get("tool_calls"),
        "seconds": round(seconds),
        "model_calls": len(meter.calls),
        "usage": usage.model_dump(),
        "cost_usd_from_gateway_usage": str(meter.cost_usd()),
        "gateway_cost_usd": str(meter.gateway_cost_usd()),
        # The engine's own inline metering (the worker's reports), for comparison.
        "engine_cost_usd": (summary.get("cost") or {}).get("usd"),
        "audit": {k: audit[k] for k in ("gateway_calls", "worker_calls", "omitted", "invented")},
        **_visits(summary),
        "denials": len(summary.get("denials") or []),
        "domain_outcome": summary.get("domain_outcome"),
        "trace": _trace(run_id),
    }
    print("LIVE REPORT", json.dumps(report))  # noqa: T201
    out_dir = os.environ.get("MRG_LIVE_REPORT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        name = f"{DOMAIN}-{RUNTIME}-{run_id}.json"
        (Path(out_dir) / name).write_text(json.dumps(report, indent=2) + "\n")
    return report


def test_one_run_on_a_live_model(tmp_path: Path) -> None:
    _check_no_key_outside_the_gateway()
    _check_runtime()
    mock_before = _mock_calls()
    run_id = f"live-{DOMAIN}-{RUNTIME}-{time.strftime('%Y%m%d-%H%M%S')}"
    launch, extra = _launch()
    # A Unix time: docker reads a bare date-time as the host's local time.
    meter = Meter(since=str(int(time.time()) - 1))
    stop = threading.Event()
    tripped: list[Decimal] = []
    watchdog = threading.Thread(target=_watch, args=(meter, run_id, stop, tripped), daemon=True)
    started = time.monotonic()
    watchdog.start()
    try:
        code, out = _mrg(
            "submit", "--run-id", run_id, "--launch", launch, *extra, "--no-resume", "--follow"
        )
    finally:
        stop.set()
        watchdog.join(timeout=60)
    seconds = time.monotonic() - started
    records = _fetch_records(run_id, tmp_path)
    # The gateway may log the last call a moment after the run ends.
    meter.read()
    summary = json.loads((records / "summary.json").read_text())
    entries = _audit_entries(records / "audit.jsonl")
    # Reported before any check, so a run that fails one (a cancelled
    # runaway, say) still leaves its report.
    report = _report(
        run_id, meter, summary, seconds, _reconciliation(entries), tripped[0] if tripped else None
    )
    assert not tripped, f"cancelled at a metered ${tripped[0]}, over MRG_LIVE_MAX_USD"
    assert seconds < RUN_TIMEOUT, seconds
    _check_audit(entries)

    # The run ended on its own (a smoke test: the model may stop at a
    # plateau or a stagnation guard short of the domain's target, but every
    # hop must work), on the live model through the gateway.
    assert summary["termination_reason"] not in (CANCELLED, FAILED), (summary, out)
    assert _mock_calls() == mock_before, "a model call reached the mock provider"
    _check_model_calls(meter)
    assert Decimal(report["cost_usd_from_gateway_usage"]) > 0
    # The gateway's own price agrees with the core's catalog, the only price list.
    gateway_cost = meter.gateway_cost_usd()
    if gateway_cost is not None:
        assert abs(gateway_cost - meter.cost_usd()) < Decimal("0.000001"), report
    if DOMAIN == "example":
        assert summary["termination_reason"] == TERMINAL_SUCCESS, out
