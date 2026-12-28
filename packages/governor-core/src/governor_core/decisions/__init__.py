"""Decision policies and calibration (architecture 7.3, plan 5.4).

- :mod:`~governor_core.decisions.policy`: ``DecisionPolicy``, reading an
  answer as a risk and turning it into an action (pure);
- :mod:`~governor_core.decisions.calibration`: calibration records per
  (question version, model) pair, and the fitting rule (pure);
- :mod:`~governor_core.decisions.binding`: the startup gate that checks a
  use's sources against the records;
- :mod:`~governor_core.decisions.use`: ``DecisionUse``, which asks, reads,
  escalates and records the policy span;
- :mod:`~governor_core.decisions.dataset`: what calibration reads back from
  traces, and the ports that read and publish it;
- :mod:`~governor_core.decisions.sources`: a use's sources and calibration
  catalog, built from settings by a composition root.
"""

from governor_core.decisions.binding import (
    BoundPolicy,
    CalibrationGateError,
    SourceBinding,
    bind_policy,
)
from governor_core.decisions.calibration import (
    MIN_PER_CLASS,
    CalibrationCatalog,
    CalibrationError,
    CalibrationFitError,
    CalibrationMetrics,
    CalibrationRecord,
    CalibrationStatus,
    FitTargets,
    LabelledRisk,
    core_calibration_records,
    dump_record,
    fit_thresholds,
    is_model_alias,
    load_calibration_records,
    parse_record,
    record_file_name,
)
from governor_core.decisions.dataset import (
    CalibrationDatasetWriter,
    CalibrationQuery,
    DecisionTraceReader,
    LabelledDecision,
    LabelledSet,
    LabelledText,
    ScoredSet,
    calibrate,
    score_labelled,
)
from governor_core.decisions.policy import (
    Action,
    AdverseReading,
    DecisionMode,
    DecisionPolicy,
    Escalation,
    Outcome,
    PolicyReadError,
    Reading,
    Thresholds,
    apply_mode,
    outcome_of,
    read_answer,
    risk_of,
)
from governor_core.decisions.sources import (
    DecisionSourceSettings,
    build_decision_source,
    build_decision_sources,
    calibration_catalog,
)
from governor_core.decisions.use import (
    DecisionResult,
    DecisionSource,
    DecisionUse,
    decision_span_name,
)

__all__ = [
    "score_labelled",
    "calibrate",
    "ScoredSet",
    "LabelledText",
    "LabelledSet",
    "LabelledDecision",
    "DecisionTraceReader",
    "CalibrationQuery",
    "CalibrationDatasetWriter",
    "MIN_PER_CLASS",
    "Action",
    "AdverseReading",
    "BoundPolicy",
    "CalibrationCatalog",
    "CalibrationError",
    "CalibrationFitError",
    "CalibrationGateError",
    "CalibrationMetrics",
    "CalibrationRecord",
    "CalibrationStatus",
    "DecisionMode",
    "DecisionPolicy",
    "DecisionResult",
    "DecisionSource",
    "DecisionSourceSettings",
    "DecisionUse",
    "Escalation",
    "FitTargets",
    "LabelledRisk",
    "Outcome",
    "PolicyReadError",
    "Reading",
    "SourceBinding",
    "Thresholds",
    "apply_mode",
    "bind_policy",
    "build_decision_source",
    "build_decision_sources",
    "calibration_catalog",
    "core_calibration_records",
    "decision_span_name",
    "dump_record",
    "fit_thresholds",
    "is_model_alias",
    "load_calibration_records",
    "outcome_of",
    "parse_record",
    "read_answer",
    "record_file_name",
    "risk_of",
]
