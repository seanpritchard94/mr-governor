"""Calibration data from Phoenix: labelled decision spans in, a dataset out (plan 5.4).

:class:`PhoenixCalibrationStore` implements the core's
``DecisionTraceReader`` and ``CalibrationDatasetWriter`` over Phoenix's REST
API (checked against the pinned 23.3.0 server's ``/openapi.json``):

- ``GET /v1/projects/{project}/spans`` with ``span_kind=DECISION``, ``name``
  set to the use's policy span name, and ``attribute`` filters on the use
  and question (``governor.decision.use:<use>``; attributes come back flat,
  keyed by their dotted names), paged by ``next_cursor``;
- ``GET /v1/projects/{project}/span_annotations`` with ``span_ids`` and
  ``include_annotation_names``, for the labels people put on those spans;
- ``POST /v1/datasets/upload?sync=true`` (``action: create``, with
  ``span_ids`` linking each example back to its span), which answers with
  the dataset's id and version id. A name that already exists is a 409.

Each span yields up to two samples: the first ask's risk under
``governor.decision.model``, and, when it escalated, the escalation
source's risk under ``governor.decision.escalation.model``. Only the
queried model's are kept, so the judge and the decision model are
calibrated apart, and at most one per span (the first ask's, if both name
the model), so one label never counts twice.

A label is the annotation's ``label`` (``true``, ``adverse`` or ``yes`` for
adverse; ``false``, ``clear`` or ``no`` for clear), or failing that its
``score`` (1 or 0). Only annotations by the query's annotator kinds count
(people, by default). A span whose labels disagree is left out and counted.

Phoenix errors become :class:`PhoenixCalibrationError`; nothing from
``httpx2`` leaves this module.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Final

import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from governor_core.decisions.dataset import (
    CalibrationQuery,
    LabelledDecision,
    LabelledSet,
)
from governor_core.decisions.use import decision_span_name
from governor_core.telemetry import DecisionAttr
from governor_core.types.json import JsonObject, JsonValue

__all__ = ["PhoenixCalibrationError", "PhoenixCalibrationStore", "parse_label"]

_PAGE: Final = 1000
"""Spans per page: the endpoint's maximum."""
_ANNOTATION_BATCH: Final = 100
"""Span ids per annotations request, so the query string stays short."""
_ADVERSE_LABELS: Final = frozenset({"true", "adverse", "yes", "1"})
_CLEAR_LABELS: Final = frozenset({"false", "clear", "no", "0"})


class PhoenixCalibrationError(Exception):
    """Phoenix refused a request or answered in a shape this adapter does not read."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        self.status = status
        super().__init__(message)


class _Vendor(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _SpanContext(_Vendor):
    span_id: str


class _Span(_Vendor):
    context: _SpanContext
    attributes: dict[str, JsonValue] = Field(default_factory=dict)


class _SpansPage(_Vendor):
    data: list[_Span]
    next_cursor: str | None = None


class _AnnotationResult(_Vendor):
    label: str | None = None
    score: float | None = None


class _Annotation(_Vendor):
    span_id: str
    name: str
    annotator_kind: str
    result: _AnnotationResult | None = None


class _AnnotationsPage(_Vendor):
    data: list[_Annotation]
    next_cursor: str | None = None


class _UploadData(_Vendor):
    dataset_id: str
    version_id: str


class _Upload(_Vendor):
    data: _UploadData


def parse_label(label: str | None, score: float | None) -> bool | None:
    """Adverse (``True``), clear (``False``) or no usable label (``None``)."""
    if label is not None:
        text = label.strip().lower()
        if text in _ADVERSE_LABELS:
            return True
        if text in _CLEAR_LABELS:
            return False
    if score is not None:
        if score == 1:
            return True
        if score == 0:
            return False
    return None


def _float(value: JsonValue | None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if 0.0 <= value <= 1.0 else None


def _str(value: JsonValue | None) -> str | None:
    return value if isinstance(value, str) and value else None


def _input_text(attributes: Mapping[str, JsonValue]) -> str | None:
    raw = _str(attributes.get("input.value"))
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return raw  # clipped by the monitor's content policy
    if isinstance(value, dict):
        return _str(value.get("text"))
    return None


class PhoenixCalibrationStore:
    """Reads labelled decision spans from one Phoenix project, and publishes datasets."""

    def __init__(self, base_url: str, http: httpx2.AsyncClient, *, project: str) -> None:
        if any(c in project for c in "/?#"):
            raise ValueError(f"a Phoenix project name cannot contain / ? or #: {project!r}")
        self._base = base_url.rstrip("/")
        self._http = http
        self._project = project

    async def _get(self, path: str, params: Sequence[tuple[str, str]]) -> object:
        query: list[tuple[str, str | int | float | bool | None]] = list(params)
        try:
            response = await self._http.get(f"{self._base}{path}", params=query)
        except httpx2.HTTPError as exc:
            raise PhoenixCalibrationError(f"Phoenix could not be reached: {exc}") from exc
        if response.status_code != 200:
            raise PhoenixCalibrationError(
                f"GET {path}: HTTP {response.status_code}: {response.text[:300]}",
                status=response.status_code,
            )
        return response.json()

    async def _spans(self, query: CalibrationQuery) -> list[_Span]:
        params: list[tuple[str, str]] = [
            ("span_kind", "DECISION"),
            ("name", decision_span_name(query.use)),
            ("attribute", f"{DecisionAttr.USE}:{query.use}"),
            ("attribute", f"{DecisionAttr.QUESTION}:{query.question}"),
            ("limit", str(min(_PAGE, query.limit))),
        ]
        if query.start is not None:
            params.append(("start_time", query.start.isoformat()))
        if query.end is not None:
            params.append(("end_time", query.end.isoformat()))
        spans: list[_Span] = []
        cursor: str | None = None
        path = f"/v1/projects/{self._project}/spans"
        while len(spans) < query.limit:
            page = self._parse(
                _SpansPage,
                await self._get(path, [*params, *([("cursor", cursor)] if cursor else [])]),
            )
            spans.extend(page.data)
            cursor = page.next_cursor
            if not cursor or not page.data:
                break
        return spans[: query.limit]

    async def _labels(
        self, span_ids: Sequence[str], query: CalibrationQuery
    ) -> dict[str, set[bool]]:
        labels: dict[str, set[bool]] = {}
        path = f"/v1/projects/{self._project}/span_annotations"
        for batch in _batches(span_ids, _ANNOTATION_BATCH):
            cursor: str | None = None
            while True:
                params = [("span_ids", i) for i in batch] + [
                    ("include_annotation_names", query.label),
                    ("limit", "10000"),
                ]
                if cursor:
                    params.append(("cursor", cursor))
                page = self._parse(_AnnotationsPage, await self._get(path, params))
                for annotation in page.data:
                    if annotation.annotator_kind not in query.annotator_kinds:
                        continue
                    result = annotation.result
                    label = parse_label(
                        result.label if result else None, result.score if result else None
                    )
                    if label is not None:
                        labels.setdefault(annotation.span_id, set()).add(label)
                cursor = page.next_cursor
                if not cursor:
                    break
        return labels

    async def labelled_decisions(self, query: CalibrationQuery) -> LabelledSet:
        spans = await self._spans(query)
        answered = [(span, sample) for span in spans for sample in _samples(span, query)]
        labels = await self._labels(sorted({s.context.span_id for s, _ in answered}), query)
        samples: list[LabelledDecision] = []
        unlabelled = conflicting = 0
        for span, sample in answered:
            found = labels.get(span.context.span_id)
            if not found:
                unlabelled += 1
                continue
            if len(found) > 1:
                conflicting += 1
                continue
            samples.append(sample.model_copy(update={"adverse": next(iter(found))}))
        return LabelledSet(
            samples=tuple(samples),
            spans=len(spans),
            unlabelled=unlabelled,
            conflicting=conflicting,
        )

    async def publish(self, name: str, samples: Sequence[LabelledDecision]) -> str:
        body: JsonObject = {
            "action": "create",
            "name": name,
            "description": "Labelled decisions for a calibration record (mr-governor, plan 5.4).",
            "inputs": [{"text": s.text or ""} for s in samples],
            "outputs": [{"adverse": s.adverse} for s in samples],
            "metadata": [
                {
                    "risk": s.risk,
                    "model": s.model,
                    "use": s.use,
                    "question": s.question,
                    "adverse_reading": s.adverse_reading,
                    "escalation": s.escalation,
                }
                for s in samples
            ],
            "span_ids": [s.span_id for s in samples],
        }
        try:
            response = await self._http.post(
                f"{self._base}/v1/datasets/upload", params={"sync": "true"}, json=body
            )
        except httpx2.HTTPError as exc:
            raise PhoenixCalibrationError(f"Phoenix could not be reached: {exc}") from exc
        if response.status_code == 409:
            raise PhoenixCalibrationError(
                f"a Phoenix dataset named {name!r} already exists", status=409
            )
        if response.status_code != 200:
            raise PhoenixCalibrationError(
                f"dataset upload: HTTP {response.status_code}: {response.text[:300]}",
                status=response.status_code,
            )
        upload = self._parse(_Upload, response.json())
        return f"phoenix:{upload.data.dataset_id}@{upload.data.version_id}"

    @staticmethod
    def _parse[M: BaseModel](model: type[M], raw: object) -> M:
        try:
            return model.model_validate(raw)
        except ValidationError as exc:
            raise PhoenixCalibrationError(f"an unreadable Phoenix reply: {exc}") from exc


def _batches(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _samples(span: _Span, query: CalibrationQuery) -> Iterator[LabelledDecision]:
    """The span's answers from ``query.model``, labelled clear until the labels are read."""
    attributes = span.attributes
    reading = _str(attributes.get(DecisionAttr.ADVERSE))
    if reading is None:
        return
    base = {
        "span_id": span.context.span_id,
        "use": query.use,
        "question": query.question,
        "model": query.model,
        "adverse_reading": reading,
        "adverse": False,
        "text": _input_text(attributes),
    }
    pairs = (
        (DecisionAttr.MODEL, DecisionAttr.RISK, False),
        (DecisionAttr.ESCALATION_MODEL, DecisionAttr.ESCALATION_RISK, True),
    )
    for model_key, risk_key, escalation in pairs:
        risk = _float(attributes.get(risk_key))
        if _str(attributes.get(model_key)) == query.model and risk is not None:
            yield LabelledDecision.model_validate({**base, "risk": risk, "escalation": escalation})
            return  # one sample per span: its one label must not count twice
