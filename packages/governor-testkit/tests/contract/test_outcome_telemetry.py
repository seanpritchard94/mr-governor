"""The ``OutcomeTelemetry`` contract against the core's null mapping."""

import pytest

from governor_core.telemetry import NoOutcomeTelemetry, OutcomeTelemetry
from governor_core.types.json import JsonObject
from governor_testkit.contracts.telemetry import OutcomeTelemetryContract


class TestNoOutcomeTelemetry(OutcomeTelemetryContract):
    @pytest.fixture
    def outcome_telemetry(self) -> OutcomeTelemetry:
        return NoOutcomeTelemetry()

    @pytest.fixture
    def outcomes(self) -> list[JsonObject]:
        return [{"anything": [1, 2]}]
