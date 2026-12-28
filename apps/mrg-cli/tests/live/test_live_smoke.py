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
``MRG_LIVE_MAX_USD`` (default 0.75 per run). Each run's report (tokens,
cost, model calls, outcome) is printed and written to
``MRG_LIVE_REPORT_DIR`` when set, for the spend ledger and the pull request.
The run must also show the boundary held on a real model: the audit's tool
calls come from the gateway and reconcile with the worker's events, every
model call went through the gateway on the stack's model, and the mock
provider saw none. (That the model is offered only its phase's tools is
checked on every compose run against the mock, which records them.)

From plan 6.4 guard-service asks Jev about each G1 item, in shadow mode,
through the gateway's decisions listener (record 0028). Those calls are in
the gateway's log too, under guard-service's own subject: the run's meter
and model checks read the worker's calls only, and with TypeSafe's key in
the stack the test checks that guard-service's classifier was answered by
Jev through the gateway, and enforced nothing.
"""

from __future__ import annotations

import io
import json
import os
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
DECISION_MODEL = "jev-1.16.0"
DECISION_SUB = "guard-service/decisions"
"""guard-service's classifier: its model and token subject (live.override.yaml)."""
MAX_USD = Decimal(os.environ.get("MRG_LIVE_MAX_USD", "0.75"))
RUN_TIMEOUT = float(os.environ.get("MRG_LIVE_TIMEOUT_SECONDS", "2400"))

# Any: JSON from the gateway's log, the engine and the mock, read field by field.
type Json = Any


def _mrg(*argv: str) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    settings = CliSettings(
        engine_url=ENGINE,
        ca_file=str(CA_FILE),
        # The stack's operator key, which init copies out: the run API answers no one else.
        operator_key_file=str(ROOT / "infra" / "compose" / "operator" / STACK / "operator.key"),
    )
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
    """The worker's model calls: every logged call but guard-service's."""
    decisions: list[Json] = field(default_factory=list)
    """guard-service's calls to the decision model (plan 6.4)."""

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
        self.decisions = [c for c in calls if c.get("jwt_sub") == DECISION_SUB]
        self.calls = [c for c in calls if c.get("jwt_sub") != DECISION_SUB]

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


PROVIDER_KEYS = ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "TYPESAFE_API_KEY")
"""The provider keys only the gateway may hold (plan 3.3 adds OpenRouter's and TypeSafe's)."""


def _check_no_key_outside_the_gateway() -> None:
    held = [name for name in PROVIDER_KEYS if name in os.environ]
    assert not held, f"the test process must not hold {held}"
    for service in ("agent-worker", "engine", "mock-llm", "guard-service"):
        env = json.loads(
            _docker("inspect", "--format", "{{json .Config.Env}}", f"{STACK}-{service}-1")
        )
        names = {item.partition("=")[0] for item in env}
        assert not names & set(PROVIDER_KEYS), service
    gateway = json.loads(
        _docker("inspect", "--format", "{{json .Config.Env}}", f"{STACK}-agentgateway-1")
    )
    key = next(i.partition("=")[2] for i in gateway if i.startswith("ANTHROPIC_API_KEY="))
    assert key and key != "mock-provider-key", "the gateway holds no live key"
    values = [i.partition("=")[2] for i in gateway if i.partition("=")[0] in PROVIDER_KEYS]
    for service in ("agent-worker", "engine", "mock-llm", "guard-service"):
        env = _docker("inspect", "--format", "{{json .Config.Env}}", f"{STACK}-{service}-1")
        assert not any(value and value in env for value in values), service


def _check_model_calls(meter: Meter) -> None:
    """The gateway logged every model call, each on the stack's model."""
    assert meter.calls, "the gateway logged no model call"
    models = {c.get("gen_ai.request.model") or c.get("agw.ai.original_model") for c in meter.calls}
    assert models == {MODEL}, models


def _check_guard_classifier(meter: Meter) -> None:
    """guard-service asked Jev through the decisions listener, and enforced nothing."""
    gateway = json.loads(
        _docker("inspect", "--format", "{{json .Config.Env}}", f"{STACK}-agentgateway-1")
    )
    if not any(i.startswith("TYPESAFE_API_KEY=") and i.partition("=")[2] for i in gateway):
        print("LIVE NOTE no TypeSafe key in the stack: the classifier check is skipped")  # noqa: T201
        return
    assert meter.decisions, "guard-service made no decision call through the gateway"
    models = {
        c.get("gen_ai.request.model") or c.get("agw.ai.original_model") for c in meter.decisions
    }
    assert models == {DECISION_MODEL}, models
    logs = subprocess.run(
        ["docker", "logs", f"{STACK}-guard-service-1"], capture_output=True, text=True, timeout=120
    )
    text = logs.stdout + logs.stderr
    # Shadow mode: a verdict the classifier gave is logged, never acted on.
    assert not [
        line for line in text.splitlines() if "guard injection at g1" in line and "acted" in line
    ]
    print("LIVE DECISIONS", json.dumps({"calls": len(meter.decisions)}))  # noqa: T201


def _check_audit(path: Path) -> Json:
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    gateway = [e for e in entries if e["kind"] == "gateway_call"]
    assert gateway and all(e["source"] == "gateway" for e in gateway)
    (summary,) = [e for e in entries if e["kind"] == "audit_reconciliation"]
    assert (summary["omitted"], summary["invented"], summary["settled"]) == (0, 0, True), summary
    # Plan 3.3: the model calls are in the audit from the gateway's record, priced there.
    models = [e for e in gateway if e["call_kind"] == "model"]
    assert models and all(e["model"] == MODEL for e in models if e["status"] == "ok")
    assert summary["model_calls"] == len(models) > 0
    assert Decimal(summary["model_cost_usd"]) > 0
    return summary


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


def _report(run_id: str, meter: Meter, summary: Json, seconds: float, audit: Json) -> Json:
    usage = meter.usage()
    report = {
        "domain": DOMAIN,
        "run_id": run_id,
        "model": MODEL,
        "outcome": summary["termination_reason"],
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
    }
    print("LIVE REPORT", json.dumps(report))  # noqa: T201
    out_dir = os.environ.get("MRG_LIVE_REPORT_DIR")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / f"{DOMAIN}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def test_one_run_on_a_live_model(tmp_path: Path) -> None:
    _check_no_key_outside_the_gateway()
    mock_before = _mock_calls()
    run_id = f"live-{DOMAIN}-{time.strftime('%Y%m%d-%H%M%S')}"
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
    assert not tripped, f"cancelled at a metered ${tripped[0]}, over MRG_LIVE_MAX_USD"
    assert seconds < RUN_TIMEOUT, seconds
    records = _fetch_records(run_id, tmp_path)
    # The gateway may log the last call a moment after the run ends.
    meter.read()
    summary = json.loads((records / "summary.json").read_text())
    audit = _check_audit(records / "audit.jsonl")
    report = _report(run_id, meter, summary, seconds, audit)

    # The run ended on its own (a smoke test: the model may stop at a
    # plateau or a stagnation guard short of the domain's target, but every
    # hop must work), on the live model through the gateway.
    assert summary["termination_reason"] not in (CANCELLED, FAILED), (summary, out)
    assert _mock_calls() == mock_before, "a model call reached the mock provider"
    _check_model_calls(meter)
    _check_guard_classifier(meter)
    assert Decimal(report["cost_usd_from_gateway_usage"]) > 0
    # The gateway's own price agrees with the core's catalog, the only price list.
    gateway_cost = meter.gateway_cost_usd()
    if gateway_cost is not None:
        assert abs(gateway_cost - meter.cost_usd()) < Decimal("0.000001"), report
    if DOMAIN == "example":
        assert summary["termination_reason"] == TERMINAL_SUCCESS, out
