"""``mrg decisions calibrate`` (plan 5.4): labelled sets and Phoenix traces in, a record out."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import httpx2
import pytest

from governor_core.decisions import (
    CalibrationStatus,
    FitTargets,
    load_calibration_records,
    parse_record,
)
from governor_core.ports.decisions import (
    Answer,
    DecisionInput,
    Probability,
    Question,
)
from governor_core.questions import question_digest
from governor_core.telemetry import DecisionAttr
from governor_mrg_cli.cli import run
from governor_mrg_cli.decisions import (
    CalibrateError,
    CalibrateRequest,
    all_questions,
    run_calibrate,
)

ROOT = Path(__file__).parents[4]
REF = "transition.justified@v1"


class _ByText:
    """Answers p = the number in the text, as a model whose scores separate the labels."""

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        return tuple(Probability(question=q.name, p=float(input.text)) for q in questions)


def _labels(tmp_path: Path, n: int, name: str = "set.jsonl") -> Path:
    path = tmp_path / name
    lines = [{"text": "0.9", "adverse": False}] * n + [{"text": "0.2", "adverse": True}] * n
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def _request(tmp_path: Path, **changes: object) -> CalibrateRequest:
    fields: dict[str, object] = {
        "question": REF,
        "model": "jev-1.16.0",
        "adverse": "when:false",
        "out": tmp_path / "records",
        "targets": FitTargets(),
        "labels": _labels(tmp_path, 3),
        "client": {"adapter": "decisions-api", "options": {}},
    }
    fields.update(changes)
    return CalibrateRequest(**fields)  # type: ignore[arg-type]  # the test's keyword fields


def test_the_catalog_is_the_core_s_and_every_domain_s() -> None:
    names = all_questions().names()
    assert "transition.justified" in names
    assert "data-science.transition-justified" in names
    assert any(n.startswith("example.") for n in names)


def test_a_labelled_set_gives_a_record_pinned_to_the_question(tmp_path: Path) -> None:
    out = io.StringIO()
    path = asyncio.run(
        run_calibrate(
            _request(tmp_path),
            questions=all_questions(),
            out=out,
            decision_client=_ByText(),
        )
    )
    record = parse_record(path.read_text())
    assert path.name == "transition.justified@v1__jev-1.16.0.yaml"
    assert record.status is CalibrationStatus.PROVISIONAL  # 3 of each label
    assert record.question_digest == question_digest(all_questions().resolve(REF))
    assert record.thresholds.upper == pytest.approx(0.45)  # risks 0.1 and 0.8
    assert record.dataset is not None and record.dataset.startswith("file:set.jsonl#sha256:")
    assert "wrote" in out.getvalue()
    assert load_calibration_records(path.parent).get(REF, "jev-1.16.0") == record


def test_twenty_of_each_label_is_calibrated(tmp_path: Path) -> None:
    request = _request(tmp_path, labels=_labels(tmp_path, 20, "big.jsonl"))
    path = asyncio.run(
        run_calibrate(
            request, questions=all_questions(), out=io.StringIO(), decision_client=_ByText()
        )
    )
    assert parse_record(path.read_text()).status is CalibrationStatus.CALIBRATED


def test_request_errors(tmp_path: Path) -> None:
    with pytest.raises(CalibrateError, match="give --labels"):
        _request(tmp_path, labels=None, client=None)
    with pytest.raises(CalibrateError, match="needs --client"):
        _request(tmp_path, client=None)
    with pytest.raises(CalibrateError, match="needs --use"):
        _request(tmp_path, labels=None, phoenix="http://p")
    with pytest.raises(CalibrateError, match="--adverse"):
        _request(tmp_path, adverse="never")
    for bad in ({"question": "transition.justified@v9"}, {"adverse": "options:a"}):
        with pytest.raises(CalibrateError):
            asyncio.run(
                run_calibrate(
                    _request(tmp_path, **bad),
                    questions=all_questions(),
                    out=io.StringIO(),
                    decision_client=_ByText(),
                )
            )


def test_a_client_naming_another_model_is_refused(tmp_path: Path) -> None:
    request = _request(
        tmp_path, client={"adapter": "decisions-api", "options": {"model": "jev-9.0.0"}}
    )
    with pytest.raises(CalibrateError, match="not --model"):
        asyncio.run(run_calibrate(request, questions=all_questions(), out=io.StringIO()))


def _phoenix(spans: list[dict[str, object]], labels: dict[str, str]) -> httpx2.AsyncClient:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/spans"):
            return httpx2.Response(200, json={"data": spans, "next_cursor": None})
        if request.url.path.endswith("/span_annotations"):
            data = [
                {
                    "span_id": sid,
                    "name": "adverse",
                    "annotator_kind": "HUMAN",
                    "result": {"label": label},
                }
                for sid, label in labels.items()
            ]
            return httpx2.Response(200, json={"data": data, "next_cursor": None})
        if request.url.path == "/v1/datasets/upload":
            return httpx2.Response(200, json={"data": {"dataset_id": "D", "version_id": "V"}})
        return httpx2.Response(404)

    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def _span(span_id: str, risk: float, reading: str = "when:false") -> dict[str, object]:
    return {
        "context": {"span_id": span_id, "trace_id": "t"},
        "attributes": {
            DecisionAttr.ADVERSE: reading,
            DecisionAttr.MODEL: "jev-1.16.0",
            DecisionAttr.RISK: risk,
        },
    }


def test_phoenix_spans_give_a_record_naming_the_dataset(tmp_path: Path) -> None:
    spans = [_span("s1", 0.9), _span("s2", 0.1), _span("s3", 0.8)]
    http = _phoenix(spans, {"s1": "true", "s2": "false", "s3": "true"})
    request = _request(
        tmp_path, labels=None, client=None, phoenix="http://p", use="transition-check"
    )
    path = asyncio.run(
        run_calibrate(request, questions=all_questions(), out=io.StringIO(), http=http)
    )
    record = parse_record(path.read_text())
    assert record.dataset == "phoenix:D@V"
    assert record.metrics is not None and record.metrics.examples == 3


def test_phoenix_spans_read_under_another_reading_are_refused(tmp_path: Path) -> None:
    http = _phoenix([_span("s1", 0.9, "when:true")], {"s1": "true"})
    request = _request(
        tmp_path, labels=None, client=None, phoenix="http://p", use="transition-check"
    )
    with pytest.raises(CalibrateError, match="read answers as"):
        asyncio.run(run_calibrate(request, questions=all_questions(), out=io.StringIO(), http=http))


def test_no_labelled_spans_is_an_error(tmp_path: Path) -> None:
    http = _phoenix([_span("s1", 0.9)], {})
    request = _request(
        tmp_path, labels=None, client=None, phoenix="http://p", use="transition-check"
    )
    with pytest.raises(CalibrateError, match="no labelled answers"):
        asyncio.run(run_calibrate(request, questions=all_questions(), out=io.StringIO(), http=http))


def test_the_command_reports_errors_with_exit_code_2(tmp_path: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    code = run(
        [
            "decisions",
            "calibrate",
            "--question",
            REF,
            "--model",
            "jev-1.16.0",
            "--adverse",
            "when:false",
            "--out",
            str(tmp_path),
        ],
        out=out,
        err=err,
    )
    assert code == 2
    assert "give --labels" in err.getvalue()
