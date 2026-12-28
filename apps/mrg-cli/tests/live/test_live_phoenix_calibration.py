"""Calibration through a real Phoenix (plan 5.4): spans out, labels on, a record back (on demand).

Skipped unless ``MRG_PHOENIX_LIVE_URL`` names a running Phoenix 23.3.0 with
authentication off (for example ``http://127.0.0.1:16106``; the calibration
README says how to start one). It makes no paid call: the decision sources
are stubs. It proves the parts unit tests cannot: that the policy span the
``PhoenixMonitor`` exports keeps the attributes ``mrg decisions calibrate``
filters and reads, that span annotations reach it, and that the dataset
upload is accepted.
"""

from __future__ import annotations

import asyncio
import io
import os
import time
import uuid
from pathlib import Path

import httpx2
import pytest

from governor_core.decisions import (
    Action,
    DecisionMode,
    DecisionPolicy,
    DecisionSource,
    DecisionUse,
    FitTargets,
    core_calibration_records,
    parse_record,
)
from governor_core.decorators import Monitoring, decorate
from governor_core.fail_mode import FailMode
from governor_core.ports.decisions import DecisionInput, Probability, StubDecisionClient
from governor_core.ports.monitor import SpanKind
from governor_core.questions import core_question_catalog
from governor_monitor_phoenix.monitor import PhoenixMonitor
from governor_monitor_phoenix.options import PhoenixOptions
from governor_mrg_cli.decisions import CalibrateRequest, all_questions, run_calibrate

URL = os.environ.get("MRG_PHOENIX_LIVE_URL", "").strip().rstrip("/")
pytestmark = pytest.mark.skipif(not URL, reason="MRG_PHOENIX_LIVE_URL is not set")

REF = "transition.justified@v1"
NAME = "transition.justified"


def test_decision_spans_in_phoenix_calibrate_into_a_record(tmp_path: Path) -> None:
    project = f"calibration-{uuid.uuid4().hex[:8]}"
    monitor = PhoenixMonitor.from_options(
        PhoenixOptions(endpoint=f"{URL}/v1/traces", project_name=project)  # type: ignore[arg-type]  # pydantic parses the URL
    )
    policy = DecisionPolicy(
        use="transition-check",
        question=REF,
        mode=DecisionMode.SHADOW,
        adverse={"when": False},  # type: ignore[arg-type]  # pydantic parses the reading
        on_adverse=Action.FLAG,
        on_uncertain=Action.FLAG,
        on_refusal=Action.FLAG,
        on_unavailable=Action.PROCEED,
    )
    ps = [0.95, 0.9, 0.85, 0.8, 0.15, 0.1, 0.05, 0.2]
    adverse = {p: p < 0.5 for p in ps}

    async def emit() -> None:
        for p in ps:
            jev = decorate(
                StubDecisionClient({NAME: Probability(question=NAME, p=p)}),
                Monitoring(monitor, SpanKind.DECISION),
                port="decisions",
            )
            use = DecisionUse(
                policy,
                sources=[DecisionSource("decisions-api", "jev-1.16.0", jev)],
                fail_mode=FailMode.OPEN,
                questions=core_question_catalog(),
                calibration=core_calibration_records(),
                monitor=monitor,
            )
            await use.decide(DecisionInput(text=f"visit p={p}"))

    asyncio.run(emit())
    monitor.shutdown()

    with httpx2.Client(base_url=URL, timeout=10) as http:
        spans: list[dict[str, object]] = []
        for _ in range(30):
            reply = http.get(
                f"/v1/projects/{project}/spans",
                params={"span_kind": "DECISION", "name": "decision.transition-check"},
            )
            spans = reply.json()["data"] if reply.status_code == 200 else []
            if len(spans) == len(ps):
                break
            time.sleep(1)
        assert len(spans) == len(ps)
        labels = []
        for span in spans:
            attributes = span["attributes"]
            assert isinstance(attributes, dict)
            risk = attributes["governor.decision.risk"]
            p = round(1 - float(risk), 6)
            context = span["context"]
            assert isinstance(context, dict)
            labels.append(
                {
                    "span_id": context["span_id"],
                    "name": "adverse",
                    "annotator_kind": "HUMAN",
                    "result": {"label": "true" if adverse[p] else "false"},
                }
            )
        reply = http.post("/v1/span_annotations", params={"sync": "true"}, json={"data": labels})
        assert reply.status_code == 200, reply.text

    request = CalibrateRequest(
        question=REF,
        model="jev-1.16.0",
        adverse="when:false",
        out=tmp_path,
        targets=FitTargets(),
        phoenix=URL,
        project=project,
        use="transition-check",
        dataset_name=f"{project}-dataset",
    )
    path = asyncio.run(run_calibrate(request, questions=all_questions(), out=io.StringIO()))
    record = parse_record(path.read_text())
    assert record.metrics is not None
    assert record.metrics.examples == len(ps)
    assert record.metrics.false_positive_rate == 0.0
    assert record.dataset is not None and record.dataset.startswith("phoenix:")
    # Risks 0.05 to 0.2 are clear and 0.8 to 0.95 adverse: the threshold sits in the gap.
    assert 0.2 < record.thresholds.upper < 0.8
