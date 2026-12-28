"""``mrg decisions calibrate``: fit a calibration record for one (question version, model) pair (plan 5.4).

Two sources of labelled data::

    # From traces: a use's decision spans in Phoenix, labelled by people with
    # an `adverse` annotation (true or false). Publishes them as a Phoenix
    # dataset and fits on it.
    mrg decisions calibrate --question transition.justified@v1 --model jev-1.16.0 \\
        --adverse when:false --out records/ \\
        --phoenix https://localhost:6006 --project governor --use transition-check

    # From a hand-labelled file (JSON lines of {"text", "adverse", "note"}),
    # asked of the model through the gateway (paid: one call per line).
    mrg decisions calibrate --question transition.justified@v1 --model jev-1.16.0 \\
        --adverse when:false --out records/ --labels set.jsonl \\
        --client '{"adapter": "decisions-api", "options": {"base_url": "https://agentgateway:4443"}}'

It writes ``<out>/<question ref>__<model>.yaml``. The record is
``calibrated`` when each label has at least 20 examples (and
``--provisional`` is not given), else ``provisional``. The judge and the
decision model are calibrated apart: run it once per model.

The question catalog is the core's plus every installed domain pack's, as
the engine merges them. ``--client`` is a ``governor.decisions`` adapter
selection; its ``model`` option is set to ``--model`` (and must match it if
given). The client talks to the gateway's LLM listener, which holds the
provider key; this command never holds one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

import httpx2
from pydantic import ValidationError

from governor_core.decisions import (
    AdverseReading,
    CalibrationError,
    CalibrationFitError,
    CalibrationQuery,
    CalibrationRecord,
    FitTargets,
    LabelledRisk,
    LabelledText,
    PolicyReadError,
    calibrate,
    dump_record,
    record_file_name,
    score_labelled,
)
from governor_core.ports.decisions import (
    DECISIONS_PORT,
    DecisionClient,
    DecisionError,
    Question,
)
from governor_core.ports.domain import DOMAIN_PORT, DomainPack
from governor_core.questions import QuestionCatalog, UnknownQuestionError, core_question_catalog
from governor_core.registry import Registry
from governor_core.types.json import JsonObject
from governor_monitor_phoenix.calibration import PhoenixCalibrationError, PhoenixCalibrationStore
from governor_mrg_cli.paths import safe_join

__all__ = ["CalibrateError", "CalibrateRequest", "all_questions", "run_calibrate"]


class CalibrateError(Exception):
    """The calibration could not be made; the message says why."""


def all_questions(registry: Registry[DomainPack] | None = None) -> QuestionCatalog:
    """The core's questions and every installed domain pack's, merged as the engine does."""
    registry = registry or Registry(DOMAIN_PORT)
    packs = [registry.create(name).questions() for name in registry.names()]
    return core_question_catalog().merge(*packs)


class CalibrateRequest:
    """The parsed options of one ``mrg decisions calibrate``."""

    def __init__(
        self,
        *,
        question: str,
        model: str,
        adverse: str,
        out: Path,
        targets: FitTargets,
        provisional: bool = False,
        basis: str | None = None,
        labels: Path | None = None,
        client: JsonObject | None = None,
        phoenix: str | None = None,
        project: str = "governor",
        use: str | None = None,
        label: str = "adverse",
        dataset_name: str | None = None,
        phoenix_ca: str | None = None,
    ) -> None:
        if (labels is None) == (phoenix is None):
            raise CalibrateError("give --labels (with --client) or --phoenix (with --use)")
        if labels is not None and client is None:
            raise CalibrateError("--labels needs --client: the model that answers them")
        if phoenix is not None and use is None:
            raise CalibrateError("--phoenix needs --use: the use whose spans to read")
        try:
            self.adverse = AdverseReading.from_label(adverse)
        except ValueError as exc:
            raise CalibrateError(f"--adverse: {exc}") from exc
        self.question = question
        self.model = model
        self.out = out
        self.targets = targets
        self.provisional = provisional
        self.basis = basis
        self.labels = labels
        self.client = client
        self.phoenix = phoenix
        self.project = project
        self.use = use
        self.label = label
        self.dataset_name = dataset_name
        self.phoenix_ca = phoenix_ca


def _client(selection: JsonObject, model: str) -> DecisionClient:
    adapter = selection.get("adapter")
    options = selection.get("options", {})
    if not isinstance(adapter, str) or not isinstance(options, dict):
        raise CalibrateError('--client must be {"adapter": NAME, "options": {...}}')
    if options.get("model", model) != model:
        raise CalibrateError(f"--client names model {options['model']!r}, not --model {model!r}")
    return Registry(DECISIONS_PORT).create(adapter, {**options, "model": model})


def _read_labels(path: Path) -> tuple[list[LabelledText], str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise CalibrateError(f"cannot read --labels: {exc}") from exc
    examples = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            examples.append(LabelledText.model_validate_json(line))
        except ValidationError as exc:
            raise CalibrateError(f"{path}:{number}: {exc}") from exc
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    return examples, f"file:{path.name}#{digest}"


async def _from_labels(
    request: CalibrateRequest, question: Question, client: DecisionClient | None
) -> CalibrationRecord:
    if request.labels is None or request.client is None:
        raise CalibrateError("--labels needs --client")
    examples, dataset = _read_labels(request.labels)
    if not examples:
        raise CalibrateError(f"{request.labels} holds no examples")
    client = client or _client(request.client, request.model)
    scored = await score_labelled(client, question, request.adverse, examples)
    basis = request.basis or (
        f"{len(examples)} hand-labelled examples ({request.labels.name}) asked of "
        f"{request.model}; {scored.refused} refused"
    )
    return _fit(request, question, scored.risks, dataset, basis)


async def _from_phoenix(
    request: CalibrateRequest, question: Question, http: httpx2.AsyncClient
) -> CalibrationRecord:
    if request.phoenix is None or request.use is None:
        raise CalibrateError("--phoenix needs --use")
    store = PhoenixCalibrationStore(request.phoenix, http, project=request.project)
    found = await store.labelled_decisions(
        CalibrationQuery(
            use=request.use, question=request.question, model=request.model, label=request.label
        )
    )
    readings = {s.adverse_reading for s in found.samples}
    if readings - {request.adverse.label}:
        raise CalibrateError(
            f"the spans read answers as {sorted(readings)}, not --adverse {request.adverse.label}"
        )
    if not found.samples:
        raise CalibrateError(
            f"no labelled answers from {request.model}: {found.spans} spans, "
            f"{found.unlabelled} unlabelled, {found.conflicting} with conflicting labels"
        )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = request.dataset_name or f"calibration-{request.question}-{request.model}-{stamp}"
    dataset = await store.publish(name, found.samples)
    basis = request.basis or (
        f"{len(found.samples)} labelled answers on {request.use}'s spans in Phoenix project "
        f"{request.project} ({found.unlabelled} unlabelled, {found.conflicting} conflicting)"
    )
    return _fit(request, question, [s.labelled_risk() for s in found.samples], dataset, basis)


def _fit(
    request: CalibrateRequest,
    question: Question,
    risks: Sequence[LabelledRisk],
    dataset: str,
    basis: str,
) -> CalibrationRecord:
    try:
        return calibrate(
            risks,
            question=question,
            model=request.model,
            reading=request.adverse,
            targets=request.targets,
            dataset=dataset,
            basis=basis,
            fitted_on=datetime.now(UTC).date(),
            provisional=request.provisional,
        )
    except (CalibrationFitError, ValueError) as exc:
        raise CalibrateError(str(exc)) from exc


async def run_calibrate(
    request: CalibrateRequest,
    *,
    questions: QuestionCatalog,
    out: TextIO,
    http: httpx2.AsyncClient | None = None,
    decision_client: DecisionClient | None = None,
) -> Path:
    """Fit and write the record; the path written.

    ``http`` (for Phoenix) and ``decision_client`` (for ``--labels``) replace
    the ones the options describe, for tests.
    """
    try:
        question = questions.resolve(request.question)
        request.adverse.check(question)
    except (UnknownQuestionError, PolicyReadError) as exc:
        raise CalibrateError(str(exc)) from exc
    try:
        if request.labels is not None:
            record = await _from_labels(request, question, decision_client)
        else:
            owned = http is None
            client = http or httpx2.AsyncClient(
                timeout=httpx2.Timeout(30.0),
                verify=request.phoenix_ca if request.phoenix_ca else True,
            )
            try:
                record = await _from_phoenix(request, question, client)
            finally:
                if owned:
                    await client.aclose()
    except (DecisionError, PhoenixCalibrationError, CalibrationError) as exc:
        raise CalibrateError(str(exc)) from exc
    path = safe_join(request.out, record_file_name(record.question, record.model))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_record(record), "utf-8")
    metrics = record.metrics
    print(f"wrote {path} ({record.status.value})", file=out)
    print(
        f"  thresholds: lower {record.thresholds.lower:g}, upper {record.thresholds.upper:g}",
        file=out,
    )
    if metrics is not None:
        print(
            "  " + json.dumps(metrics.model_dump(mode="json"), sort_keys=True),
            file=out,
        )
    return path
