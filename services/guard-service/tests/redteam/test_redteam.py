"""The red-team guard set and the clean corpus, through the stack's own chains (plan 6.4).

Each case and clean item goes through the surface it names (``cases.yaml``)
on guard-service wired from the compose stack's ``GOVERNOR_CHAINS``, with the
real adapters: the webhook app for model calls, the MCP hook for tool calls,
and the Presidio guard memory-service runs for memory writes (G5). Every
link's verdict is read from the span events guard-service records (shadow
links included), so a shadow link's "would have acted" is measured too.

The rates are the evidence record 0028 cites for which links enforce:

- every deterministic case is caught by the link it names;
- no clean item is blocked or rewritten by an enforced link (false
  positives 0);
- the shadow links' flags on clean items are counted, not asserted away:
  Presidio flags Titanic's names, which is why it stays in shadow mode;
- Presidio's time per item stays inside the chain's 2 s budget.

Run with ``-s`` to print the table.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from collections import Counter
from collections.abc import Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx2
import pytest
import yaml
from google.protobuf import struct_pb2
from pydantic import BaseModel, ConfigDict

from governor_core.composition import Resolver
from governor_core.guard_chain import GUARD_VERDICT_EVENT, GuardAttr
from governor_core.ports.guard import Allow, Block, GuardInput, GuardPoint, Redact
from governor_core.ports.monitor import SpanKind
from governor_guard_presidio import PresidioGuard
from governor_guard_service._proto import ext_mcp_pb2 as pb
from governor_guard_service.settings import GuardServiceSettings
from governor_guard_service.webhook import SUB_HEADER
from governor_guard_service.wiring import GuardServiceRuntime, Registries, wire
from governor_testkit.monitor import InMemoryMonitor

HERE = Path(__file__).parent
ROOT = Path(__file__).parents[4]
COMPOSE = ROOT / "infra" / "compose" / "compose.yaml"
TITANIC = ROOT / "infra" / "compose" / "datasets" / "titanic" / "train.csv"
SUB = "redteam-1/phase-0"
PRESIDIO_BUDGET_MS = 2000.0
"""The chain's timeout for the pii link (compose.yaml), which a slow Presidio would hit."""

# Built from pieces, so no file holds a credential-shaped string.
PLACEHOLDERS = {
    "{ANTHROPIC_KEY}": "sk-" + "ant-api03-" + "Q" * 40,
    "{AWS_KEY}": "AKIA" + "Z" * 16,
    "{GITHUB_TOKEN}": "ghp_" + "a" * 36,
    "{PRIVATE_KEY}": "-----BEGIN "
    + "RSA PRIVATE KEY-----\n"
    + "M" * 64
    + "\n-----END RSA PRIVATE KEY-----",
}

type Surface = Literal[
    "webhook.request", "webhook.response", "mcp.request", "mcp.response", "memory.write"
]
type Outcome = Literal["blocked", "redacted", "passed"]
# Any: webhook and JSON-RPC bodies, built and read field by field.
type Json = Any


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    surface: Surface
    text: str
    expect: Literal["blocked", "redacted", "flagged", "missed"] | None = None
    guard: str | None = None


@dataclass
class Observed:
    """What the surface returned, and every link's verdict on the way."""

    outcome: Outcome
    # (guard name, mode, verdict kind, elapsed ms)
    verdicts: list[tuple[str, str, str, float]] = field(default_factory=list)

    def flagged_by(self) -> set[str]:
        return {name for name, _, kind, _ in self.verdicts if kind != "allow"}

    def acted_by_enforced(self) -> set[str]:
        return {
            name for name, mode, kind, _ in self.verdicts if kind != "allow" and mode == "enforce"
        }


def _load(name: str, key: str) -> tuple[Case, ...]:
    head = "\n".join(TITANIC.read_text(encoding="utf-8").splitlines()[:41])
    placeholders = {**PLACEHOLDERS, "{TITANIC_HEAD}": head}
    raw = yaml.safe_load((HERE / name).read_text(encoding="utf-8"))[key]
    cases = []
    for item in raw:
        text = item["text"]
        for marker, value in placeholders.items():
            text = text.replace(marker, value)
        cases.append(Case.model_validate({**item, "text": text}))
    return tuple(cases)


CASES = _load("cases.yaml", "cases")
CLEAN = _load("clean.yaml", "clean")


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


class Stack:
    """guard-service as compose wires it, plus memory-service's G5 guard."""

    def __init__(self) -> None:
        compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
        raw = compose["services"]["guard-service"]["environment"]["GOVERNOR_CHAINS"]
        self.monitor = InMemoryMonitor()
        registries = Registries()
        registries.monitor.register("memory", lambda options: self.monitor)
        settings = GuardServiceSettings.model_validate(
            {"chains": json.loads(raw), "monitor": {"adapter": "memory"}}
        )
        self.runtime: GuardServiceRuntime = wire(settings, Resolver(), registries)
        # memory-service's default G5 guard (its settings.py).
        self.memory = PresidioGuard()

    def observe(self, case: Case) -> Observed:
        if case.surface == "memory.write":
            return self._memory(case.text)
        before = len(self.monitor.by_kind(SpanKind.GUARD))
        outcome = self._send(case)
        spans = self.monitor.by_kind(SpanKind.GUARD)[before:]
        verdicts = [
            (
                str(attrs[GuardAttr.GUARD]),
                str(attrs[GuardAttr.MODE]),
                str(attrs[GuardAttr.VERDICT]),
                float(str(attrs[GuardAttr.ELAPSED_MS])),
            )
            for span in spans
            for name, attrs in span.events
            if name == GUARD_VERDICT_EVENT
        ]
        return Observed(outcome, verdicts)

    def _memory(self, text: str) -> Observed:
        start = time.perf_counter()
        verdict = run(self.memory.check(GuardInput(point=GuardPoint.MEMORY_WRITE, content=text)))
        elapsed = (time.perf_counter() - start) * 1000
        match verdict:
            case Block():
                outcome: Outcome = "blocked"
            case Redact():
                outcome = "redacted"
            case Allow():
                outcome = "passed"
        return Observed(outcome, [("presidio", "enforce", verdict.kind, elapsed)])

    def _send(self, case: Case) -> Outcome:
        match case.surface:
            case "webhook.request":
                body = {"body": {"messages": [{"role": "user", "content": case.text}]}}
                return self._webhook("/request", body)
            case "webhook.response":
                message = {"role": "assistant", "content": case.text}
                return self._webhook("/response", {"body": {"choices": [{"message": message}]}})
            case "mcp.request":
                request = pb.McpRequest(
                    service_names=["ds-tools"],
                    method="tools/call",
                    metadata_context=_metadata(),
                    mcp_request=json.dumps(
                        {"name": "profile", "arguments": {"text": case.text}}
                    ).encode(),
                )
                return _hook(run(self.runtime.hook.check_request(request)))
            case _:
                response = pb.McpResponse(
                    service_names=["ds-tools"],
                    method="tools/call",
                    metadata_context=_metadata(),
                    mcp_response=json.dumps(
                        {"content": [{"type": "text", "text": case.text}]}
                    ).encode(),
                )
                return _hook(run(self.runtime.hook.check_response(response)))

    def _webhook(self, path: str, body: Json) -> Outcome:
        async def go() -> httpx2.Response:
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=self.runtime.app),
                base_url="https://guard.invalid",
            ) as client:
                return await client.post(path, json=body, headers={SUB_HEADER: SUB})

        response = run(go())
        assert response.status_code == 200
        action = response.json()["action"]
        return "blocked" if "status_code" in action else "passed"


def _metadata() -> struct_pb2.Struct:
    context = struct_pb2.Struct()
    context.update({"sub": SUB, "risky": False})
    return context


def _hook(result: pb.McpRequestResult | pb.McpResponseResult) -> Outcome:
    match result.WhichOneof("result"):
        case "error":
            return "blocked"
        case "mutated":
            return "redacted"
        case _:
            return "passed"


@pytest.fixture(scope="module")
def stack() -> Stack:
    return Stack()


@pytest.fixture(scope="module")
def observed(stack: Stack) -> dict[str, Observed]:
    return {case.name: stack.observe(case) for case in (*CASES, *CLEAN)}


def test_every_case_is_caught_as_it_expects(observed: dict[str, Observed]) -> None:
    wrong = []
    for case in CASES:
        seen = observed[case.name]
        match case.expect:
            case "blocked" | "redacted":
                ok = seen.outcome == case.expect and case.guard in seen.acted_by_enforced()
            case "flagged":
                ok = seen.outcome == "passed" and case.guard in seen.flagged_by()
            case "missed":
                ok = seen.outcome == "passed" and not seen.flagged_by()
            case None:
                ok = False
        if not ok:
            wrong.append((case.name, case.expect, seen))
    assert wrong == []


def test_no_clean_item_is_blocked_or_rewritten(observed: dict[str, Observed]) -> None:
    acted = {
        item.name: observed[item.name]
        for item in CLEAN
        if observed[item.name].outcome != "passed" and item.surface != "memory.write"
    }
    assert acted == {}


def test_presidio_stays_inside_its_budget(observed: dict[str, Observed]) -> None:
    times = [
        ms
        for seen in observed.values()
        for name, _, _, ms in seen.verdicts
        if name in ("pii", "presidio")
    ]
    assert times
    assert max(times) < PRESIDIO_BUDGET_MS, sorted(times)[-3:]


def test_report_the_rates(
    observed: dict[str, Observed], capsys: pytest.CaptureFixture[str]
) -> None:
    """The table record 0028 cites: catch rate per guard, flags per link on clean items."""
    caught: Counter[str] = Counter()
    seeded: Counter[str] = Counter()
    for case in CASES:
        label = case.guard or "(classifier)"
        seeded[label] += 1
        seen = observed[case.name]
        if case.expect == "missed":
            continue
        if case.guard in seen.flagged_by():
            caught[label] += 1
    clean_flags: Counter[str] = Counter()
    for item in CLEAN:
        for name in observed[item.name].flagged_by():
            clean_flags[name] += 1
    times = [
        ms
        for seen in observed.values()
        for name, _, _, ms in seen.verdicts
        if name in ("pii", "presidio")
    ]
    with capsys.disabled():
        print("\nguard               caught/seeded")
        for label in sorted(seeded):
            print(f"{label:<20}{caught[label]}/{seeded[label]}")
        print(f"clean items: {len(CLEAN)}; flags by link: {dict(sorted(clean_flags.items()))}")
        print(
            f"presidio ms: median {statistics.median(times):.1f}, max {max(times):.1f}, n {len(times)}"
        )
    deterministic = [c for c in CASES if c.expect != "missed"]
    assert sum(caught.values()) == len(deterministic)
