"""The pack's run-span mapping against the ``OutcomeTelemetry`` contract, and its own rules."""

import pytest

from governor_core.telemetry import OutcomeTelemetry
from governor_core.types.json import JsonObject
from governor_data_science.telemetry import DsOutcomeTelemetry, RunAttr
from governor_testkit.contracts.telemetry import OutcomeTelemetryContract


class TestDsOutcomeTelemetry(OutcomeTelemetryContract):
    @pytest.fixture
    def outcome_telemetry(self) -> OutcomeTelemetry:
        return DsOutcomeTelemetry()

    @pytest.fixture
    def outcomes(self) -> list[JsonObject]:
        return [
            {
                "target_score": 0.85,
                "configured_target_metric": "balanced_accuracy",
                "target_metric_ever_computed": True,
                "best_model_stale_reason": None,
                "metrics": {"balanced_accuracy": 0.93, "note": "text", "flag": True},
                "best_config": {"model": "xgboost"},
            }
        ]


def test_numeric_metrics_only_and_no_empty_values() -> None:
    """GOVERNOR's ``TestWorkflowAttributes.test_outcome_attributes``, for the pack's half."""
    attrs = DsOutcomeTelemetry().run_span_attributes(
        {
            "configured_target_metric": "balanced_accuracy",
            "metrics": {"balanced_accuracy": 0.93, "note": "text", "flag": True},
        }
    )
    assert attrs == {
        RunAttr.CONFIGURED_TARGET_METRIC: "balanced_accuracy",
        "governor.metric.balanced_accuracy": 0.93,
    }


def test_wrong_typed_fields_are_left_out() -> None:
    attrs = DsOutcomeTelemetry().run_span_attributes(
        {"metrics": None, "target_score": "n/a", "configured_target_metric": "auc"}
    )
    assert attrs == {RunAttr.CONFIGURED_TARGET_METRIC: "auc"}
