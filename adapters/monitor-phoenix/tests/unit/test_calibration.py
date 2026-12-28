"""The Phoenix calibration store (plan 5.4) against a fake Phoenix with the 23.3.0 REST shapes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from typing import Any

import httpx2
import pytest

from governor_core.decisions import CalibrationQuery, LabelledDecision
from governor_core.telemetry import DecisionAttr
from governor_core.types.json import JsonObject
from governor_monitor_phoenix.calibration import (
    PhoenixCalibrationError,
    PhoenixCalibrationStore,
    parse_label,
)

BASE = "http://phoenix.test"
QUERY = CalibrationQuery(
    use="transition-check", question="transition.justified@v1", model="jev-1.16.0"
)


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def _span(span_id: str, **attributes: object) -> JsonObject:
    base: dict[str, object] = {
        DecisionAttr.USE: "transition-check",
        DecisionAttr.QUESTION: "transition.justified@v1",
        DecisionAttr.ADVERSE: "when:false",
        "input.value": json.dumps({"text": f"visit {span_id}"}),
    }
    base.update(attributes)
    return {
        "id": f"g-{span_id}",
        "name": "decision.transition-check",
        "context": {"trace_id": "t" * 32, "span_id": span_id},
        "span_kind": "DECISION",
        "parent_id": None,
        "start_time": "2026-12-28T00:00:00+00:00",
        "end_time": "2026-12-28T00:00:01+00:00",
        "status_code": "OK",
        "status_message": "",
        "attributes": base,  # type: ignore[dict-item]  # JSON values built above
        "events": [],
    }


def _annotation(
    span_id: str, label: str | None, *, kind: str = "HUMAN", score: float | None = None
) -> JsonObject:
    return {
        "id": f"a-{span_id}-{label}",
        "created_at": "2026-12-28T00:00:00+00:00",
        "updated_at": "2026-12-28T00:00:00+00:00",
        "source": "APP",
        "user_id": None,
        "name": "adverse",
        "annotator_kind": kind,
        "result": {"label": label, "score": score, "explanation": None},
        "metadata": {},
        "identifier": "",
        "span_id": span_id,
    }


class FakePhoenix:
    def __init__(self, pages: list[list[JsonObject]], annotations: list[JsonObject]) -> None:
        self.pages = pages
        self.annotations = annotations
        self.requests: list[httpx2.Request] = []
        self.uploads: list[JsonObject] = []
        self.upload_status = 200

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/projects/governor/spans":
            index = int(request.url.params.get("cursor") or 0)
            next_cursor = str(index + 1) if index + 1 < len(self.pages) else None
            return httpx2.Response(
                200, json={"data": self.pages[index], "next_cursor": next_cursor}
            )
        if path == "/v1/projects/governor/span_annotations":
            wanted = set(request.url.params.get_list("span_ids"))
            data = [a for a in self.annotations if a["span_id"] in wanted]
            return httpx2.Response(200, json={"data": data, "next_cursor": None})
        if path == "/v1/datasets/upload":
            body = json.loads(request.content)
            self.uploads.append(body)
            if self.upload_status != 200:
                return httpx2.Response(self.upload_status, text="exists")
            return httpx2.Response(
                200,
                json={
                    "data": {
                        "dataset_id": "RGF0YXNldDox",
                        "version_id": "VjE=",
                        "num_created_examples": len(body["inputs"]),
                        "num_updated_examples": 0,
                        "num_deleted_examples": 0,
                    }
                },
            )
        return httpx2.Response(404)

    def store(self) -> PhoenixCalibrationStore:
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(self.handler))
        return PhoenixCalibrationStore(BASE, http, project="governor")


def test_labelled_decisions_reads_spans_and_people_s_labels() -> None:
    fake = FakePhoenix(
        pages=[
            [
                _span("a1", **{DecisionAttr.MODEL: "jev-1.16.0", DecisionAttr.RISK: 0.9}),
                _span("a2", **{DecisionAttr.MODEL: "jev-1.16.0", DecisionAttr.RISK: 0.1}),
            ],
            [
                # Escalated: Jev's answer and the judge's are both on the span.
                _span(
                    "a3",
                    **{
                        DecisionAttr.MODEL: "jev-1.16.0",
                        DecisionAttr.RISK: 0.5,
                        DecisionAttr.ESCALATION_MODEL: "claude-haiku-5-5",
                        DecisionAttr.ESCALATION_RISK: 0.7,
                    },
                ),
                _span("a4", **{DecisionAttr.MODEL: "jev-1.16.0", DecisionAttr.RISK: 0.4}),
                _span("a5", **{DecisionAttr.MODEL: "jev-1.16.0", DecisionAttr.RISK: 0.3}),
                _span("a6", **{DecisionAttr.MODEL: "claude-haiku-5-5", DecisionAttr.RISK: 0.3}),
            ],
        ],
        annotations=[
            _annotation("a1", "true"),
            _annotation("a2", "clear"),
            _annotation("a3", None, score=1),
            _annotation("a4", "true"),
            _annotation("a4", "false"),  # people disagree
            _annotation("a5", "true", kind="LLM"),  # not a person's label
            _annotation("a6", "true"),
        ],
    )
    found = run(fake.store().labelled_decisions(QUERY))
    assert found.spans == 6
    assert [(s.span_id, s.risk, s.adverse) for s in found.samples] == [
        ("a1", 0.9, True),
        ("a2", 0.1, False),
        ("a3", 0.5, True),
    ]
    assert found.conflicting == 1
    assert found.unlabelled == 1  # a5; a6 is another model's answer
    assert found.samples[0].text == "visit a1"
    spans = fake.requests[0].url.params
    assert spans.get_list("attribute") == [
        "governor.decision.use:transition-check",
        "governor.decision.question:transition.justified@v1",
    ]
    assert spans.get("span_kind") == "DECISION"
    assert spans.get("name") == "decision.transition-check"


def test_the_judge_s_escalation_answers_are_its_own_samples() -> None:
    fake = FakePhoenix(
        pages=[
            [
                _span(
                    "b1",
                    **{
                        DecisionAttr.MODEL: "jev-1.16.0",
                        DecisionAttr.RISK: 0.5,
                        DecisionAttr.ESCALATION_MODEL: "claude-haiku-5-5",
                        DecisionAttr.ESCALATION_RISK: 0.7,
                    },
                )
            ]
        ],
        annotations=[_annotation("b1", "adverse")],
    )
    query = QUERY.model_copy(update={"model": "claude-haiku-5-5"})
    [sample] = run(fake.store().labelled_decisions(query)).samples
    assert sample.escalation
    assert sample.risk == 0.7


def test_publish_uploads_a_linked_dataset() -> None:
    fake = FakePhoenix(pages=[[]], annotations=[])
    sample = LabelledDecision(
        span_id="a1",
        use="transition-check",
        question="transition.justified@v1",
        model="jev-1.16.0",
        adverse_reading="when:false",
        risk=0.9,
        adverse=True,
        text="visit",
    )
    ref = run(fake.store().publish("calibration-x", [sample]))
    assert ref == "phoenix:RGF0YXNldDox@VjE="
    [body] = fake.uploads
    assert body["action"] == "create"
    assert body["span_ids"] == ["a1"]
    assert body["outputs"] == [{"adverse": True}]
    assert fake.requests[-1].url.params.get("sync") == "true"
    fake.upload_status = 409
    with pytest.raises(PhoenixCalibrationError, match="already exists"):
        run(fake.store().publish("calibration-x", [sample]))


def test_phoenix_errors_are_typed() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, text="Invalid token")

    store = PhoenixCalibrationStore(
        BASE, httpx2.AsyncClient(transport=httpx2.MockTransport(refuse)), project="governor"
    )
    with pytest.raises(PhoenixCalibrationError) as caught:
        run(store.labelled_decisions(QUERY))
    assert caught.value.status == 401
    with pytest.raises(ValueError):
        PhoenixCalibrationStore(BASE, httpx2.AsyncClient(), project="a/b")


@pytest.mark.parametrize(
    ("label", "score", "expected"),
    [
        ("true", None, True),
        ("Adverse", None, True),
        ("no", None, False),
        (None, 1.0, True),
        (None, 0.0, False),
        ("maybe", 0.5, None),
        (None, None, None),
    ],
)
def test_parse_label(label: str | None, score: float | None, expected: bool | None) -> None:
    assert parse_label(label, score) is expected


def test_one_span_gives_one_sample_even_when_both_answers_are_the_model_s() -> None:
    fake = FakePhoenix(
        pages=[
            [
                _span(
                    "c1",
                    **{
                        DecisionAttr.MODEL: "claude-haiku-5-5",
                        DecisionAttr.RISK: 0.4,
                        DecisionAttr.ESCALATION_MODEL: "claude-haiku-5-5",
                        DecisionAttr.ESCALATION_RISK: 0.42,
                    },
                )
            ]
        ],
        annotations=[_annotation("c1", "true")],
    )
    query = QUERY.model_copy(update={"model": "claude-haiku-5-5"})
    [sample] = run(fake.store().labelled_decisions(query)).samples
    assert sample.risk == 0.4
    assert not sample.escalation
