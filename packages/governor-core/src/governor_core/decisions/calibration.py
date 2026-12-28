"""Calibration records: thresholds fitted for one (question version, model) pair (architecture 7.3, plan 5.4).

Probabilities differ between models, so a threshold is only meaningful for
the model it was fitted on and the exact question it was asked. A
:class:`CalibrationRecord` names both: the question by its reference
(``name@v<version>``) and its content digest (5.3's ``question_digest``),
and the model by its exact id. The judge and the decision model get separate
records for the same question.

- **Calibrated** records were fitted on a labelled dataset at least
  :data:`MIN_PER_CLASS` examples of each label strong; only they let a use
  block (``DecisionPolicy.can_block``).
- **Provisional** records hold thresholds from the vendor's guidance or a
  small labelled set. Advisory and shadow uses may run on them, and their
  ``DECISION`` spans become the data for a real record.

Records are YAML files, one record per file, written by ``mrg decisions
calibrate`` and reviewed like code. :func:`load_calibration_records` reads a
directory of them; :func:`core_calibration_records` is the set this package
ships for the core's questions.

:func:`fit_thresholds` is the fitting rule, a pure function over labelled
risks: the upper threshold is the lowest that keeps the false positive rate
(clear examples at or above it, over all clear examples) within its target,
and the lower threshold the highest that keeps the miss rate (adverse
examples below it, over all adverse examples) within its target. Examples
between them are the uncertain band.
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date
from enum import StrEnum
from importlib.resources import files
from pathlib import Path
from typing import Final, Self

import yaml
from pydantic import Field, NonNegativeInt, field_validator, model_validator

from governor_core.decisions.policy import AdverseReading, Thresholds
from governor_core.lifecycle.loader import StrictYamlLoader
from governor_core.types.base import FrozenModel

__all__ = [
    "MIN_PER_CLASS",
    "CalibrationCatalog",
    "CalibrationError",
    "CalibrationFitError",
    "CalibrationMetrics",
    "CalibrationRecord",
    "CalibrationStatus",
    "FitTargets",
    "LabelledRisk",
    "core_calibration_records",
    "dump_record",
    "fit_thresholds",
    "is_model_alias",
    "load_calibration_records",
    "parse_record",
    "record_file_name",
]

MIN_PER_CLASS: Final = 20
"""Examples of each label a fit needs before its record may be ``calibrated``."""

_ALIAS: Final = re.compile(r"(^|[-_.])(latest|preview|beta|nightly)$")


def is_model_alias(model: str) -> bool:
    """Whether ``model`` names a moving alias (``jev-latest``) rather than an exact version.

    An alias can change the model under a record with no configuration
    change (review queue, Spike S4 item 5), so no record may name one.
    """
    return _ALIAS.search(model) is not None


class CalibrationError(ValueError):
    """A record file is unreadable, or the records break a catalog rule."""


class CalibrationFitError(ValueError):
    """The labelled data cannot give thresholds that meet the targets."""


class CalibrationStatus(StrEnum):
    CALIBRATED = "calibrated"
    PROVISIONAL = "provisional"


class FitTargets(FrozenModel):
    """What a fit must meet. Rates are fractions, 0 to 1."""

    max_false_positive_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    """Of the clear examples, the most that may read as adverse."""
    max_miss_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    """Of the adverse examples, the most that may read as clear."""


class LabelledRisk(FrozenModel):
    """One example: the risk a model gave it, and whether a person labelled it adverse."""

    risk: float = Field(ge=0.0, le=1.0)
    adverse: bool


class CalibrationMetrics(FrozenModel):
    """How the fitted thresholds score on the data they were fitted on."""

    examples: NonNegativeInt
    adverse: NonNegativeInt
    clear: NonNegativeInt
    false_positive_rate: float = Field(ge=0.0, le=1.0)
    """Clear examples at or above ``upper``, over all clear examples."""
    miss_rate: float = Field(ge=0.0, le=1.0)
    """Adverse examples below ``lower``, over all adverse examples."""
    uncertain_rate: float = Field(ge=0.0, le=1.0)
    """Examples in the band, over all examples: how often the use escalates."""
    adverse_recall: float = Field(ge=0.0, le=1.0)
    """Adverse examples at or above ``upper``, over all adverse examples."""


class CalibrationRecord(FrozenModel):
    """Thresholds for one (question version, model) pair, and where they came from."""

    question: str = Field(pattern=r"^[a-z][a-z0-9_.-]*@v[1-9][0-9]*$")
    question_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    """The digest of the question's content when it was fitted (``question_digest``)."""
    model: str = Field(min_length=1)
    status: CalibrationStatus
    adverse: AdverseReading
    """The reading the risks were computed under; a use must read answers the same way."""
    thresholds: Thresholds
    basis: str = Field(min_length=1)
    """Where the thresholds came from, for a reviewer: the data or the guidance."""
    dataset: str | None = None
    """The labelled data: a Phoenix dataset (``phoenix:<id>@<version>``) or a file and its digest."""
    targets: FitTargets | None = None
    metrics: CalibrationMetrics | None = None
    fitted_on: date

    @field_validator("model")
    @classmethod
    def _exact(cls, value: str) -> str:
        if is_model_alias(value):
            raise ValueError(f"{value!r} is a moving alias: a record names an exact model version")
        return value

    @model_validator(mode="after")
    def _calibrated_has_evidence(self) -> Self:
        if self.status is CalibrationStatus.CALIBRATED:
            if self.metrics is None or self.dataset is None or self.targets is None:
                raise ValueError("a calibrated record needs its dataset, targets and metrics")
            if min(self.metrics.adverse, self.metrics.clear) < MIN_PER_CLASS:
                raise ValueError(
                    f"a calibrated record needs at least {MIN_PER_CLASS} examples of each "
                    "label; mark it provisional"
                )
        return self

    @property
    def key(self) -> tuple[str, str]:
        return (self.question, self.model)

    @property
    def id(self) -> str:
        """``<question ref>:<model>``, as spans name it."""
        return f"{self.question}:{self.model}"


def record_file_name(question: str, model: str) -> str:
    """The file a record is kept in: ``<question ref>__<model>.yaml``."""
    return f"{question}__{model}.yaml"


class CalibrationCatalog(FrozenModel):
    """Every record a deployment has. At most one per (question version, model)."""

    records: tuple[CalibrationRecord, ...] = ()

    @model_validator(mode="after")
    def _unique(self) -> Self:
        counts = Counter(r.key for r in self.records)
        repeated = sorted(f"{q}:{m}" for (q, m), n in counts.items() if n > 1)
        if repeated:
            raise ValueError(f"more than one calibration record for {repeated}")
        return self

    def get(self, question: str, model: str) -> CalibrationRecord | None:
        return next((r for r in self.records if r.key == (question, model)), None)

    def merge(self, *others: CalibrationCatalog) -> CalibrationCatalog:
        """One catalog from several; a (question, model) pair two of them hold is an error."""
        try:
            return CalibrationCatalog(records=tuple(r for c in (self, *others) for r in c.records))
        except ValueError as exc:
            raise CalibrationError(str(exc)) from exc


def parse_record(text: str, *, source: str = "<record>") -> CalibrationRecord:
    """One record from YAML. Raises :class:`CalibrationError` for unreadable YAML."""
    try:
        raw = yaml.load(text, Loader=StrictYamlLoader)  # a SafeLoader subclass
    except yaml.YAMLError as exc:
        raise CalibrationError(f"{source} is not valid YAML: {exc}") from exc
    try:
        return CalibrationRecord.model_validate(raw)
    except ValueError as exc:
        raise CalibrationError(f"{source}: {exc}") from exc


def dump_record(record: CalibrationRecord) -> str:
    """The YAML for ``record``, as ``mrg decisions calibrate`` writes it."""
    data = record.model_dump(mode="json", exclude_none=True)
    data["adverse"] = record.adverse.model_dump(mode="json", exclude_defaults=True)
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=88)
    return (
        "# A calibration record (plan 5.4), written by `mrg decisions calibrate`.\n"
        "# Reviewed like code: the thresholds decide what this use flags or denies.\n" + body
    )


def _parse_files(entries: Iterable[tuple[str, str]]) -> CalibrationCatalog:
    records = []
    for name, text in entries:
        record = parse_record(text, source=name)
        expected = record_file_name(record.question, record.model)
        if Path(name).name != expected:
            raise CalibrationError(f"{name} holds the record for {record.id}: name it {expected}")
        records.append(record)
    try:
        return CalibrationCatalog(records=tuple(records))
    except ValueError as exc:
        raise CalibrationError(str(exc)) from exc


def load_calibration_records(directory: Path) -> CalibrationCatalog:
    """Every ``*.yaml`` record in ``directory`` (not recursive). A missing directory is an error."""
    if not directory.is_dir():
        raise CalibrationError(f"no calibration directory at {directory}")
    paths = sorted(directory.glob("*.yaml"))
    return _parse_files((str(p), p.read_text(encoding="utf-8")) for p in paths)


@functools.cache
def core_calibration_records() -> CalibrationCatalog:
    """The records this package ships for the core's questions (``records/``)."""
    root = files(__package__).joinpath("records")
    entries = sorted(
        (entry.name, entry.read_text(encoding="utf-8"))
        for entry in root.iterdir()
        if entry.name.endswith(".yaml")
    )
    return _parse_files(entries)


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def _below(candidates: Sequence[float], index: int) -> float:
    """Halfway from ``candidates[index]`` down to the next lower candidate (or itself, at 0).

    Every value in that gap classifies the data the same way; the midpoint
    leaves a margin on both sides rather than sitting on an observed risk.
    """
    low = candidates[index - 1] if index > 0 else 0.0
    high = candidates[index]
    if low == high:  # the lowest candidate is 0: nothing lies below it
        return high
    mid = (low + high) / 2
    if not low < mid:  # adjacent floats: no value lies strictly between
        return high
    # Rounded for a readable record, unless rounding would leave the gap
    # (two candidates closer than 1e-6) and classify the data differently.
    rounded = round(mid, 6)
    return rounded if low < rounded <= high else mid


def fit_thresholds(
    samples: Sequence[LabelledRisk], targets: FitTargets
) -> tuple[Thresholds, CalibrationMetrics]:
    """Thresholds that meet ``targets`` on ``samples``, and how they score.

    The candidates are the risks the samples hold. ``upper`` comes from the
    lowest candidate whose false positive rate is within target, and
    ``lower`` from the highest whose miss rate is; each is then moved to the
    midpoint of the gap below its candidate, which classifies the data the
    same way with a margin. ``lower`` is capped at ``upper``. Raises
    :class:`CalibrationFitError` if either label is missing or no upper
    threshold meets the target (clear examples at risk 1).
    """
    adverse = sorted(s.risk for s in samples if s.adverse)
    clear = sorted(s.risk for s in samples if not s.adverse)
    if not adverse or not clear:
        raise CalibrationFitError("a fit needs examples of both labels")
    candidates = sorted({s.risk for s in samples})

    def fpr(t: float) -> float:
        return _rate(sum(r >= t for r in clear), len(clear))

    def miss(t: float) -> float:
        return _rate(sum(r < t for r in adverse), len(adverse))

    uppers = [i for i, t in enumerate(candidates) if fpr(t) <= targets.max_false_positive_rate]
    if not uppers:
        raise CalibrationFitError(
            "no threshold keeps the false positive rate within "
            f"{targets.max_false_positive_rate:g}: clear examples reach risk 1"
        )
    upper = _below(candidates, uppers[0])
    # Nothing is below the lowest candidate, so it always meets the miss target.
    lowers = [i for i, t in enumerate(candidates) if miss(t) <= targets.max_miss_rate]
    lower = min(_below(candidates, lowers[-1]), upper)
    thresholds = Thresholds(lower=lower, upper=upper)
    if fpr(upper) > targets.max_false_positive_rate or miss(lower) > targets.max_miss_rate:
        raise CalibrationFitError(  # a guard: the midpoints keep both rates as chosen
            f"thresholds {thresholds} do not meet the targets on the data they were fitted on"
        )
    in_band = sum(lower <= s.risk < upper for s in samples)
    metrics = CalibrationMetrics(
        examples=len(samples),
        adverse=len(adverse),
        clear=len(clear),
        false_positive_rate=fpr(upper),
        miss_rate=miss(lower),
        uncertain_rate=_rate(in_band, len(samples)),
        adverse_recall=_rate(sum(r >= upper for r in adverse), len(adverse)),
    )
    return thresholds, metrics
