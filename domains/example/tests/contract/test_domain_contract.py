"""The example pack passes the ``DomainPack`` contract (it is the suite's reference pack, plan 1.10)
and the ``OutcomeTelemetry`` contract."""

import pytest

from governor_core.engine.profile import control_plane_tools
from governor_core.policy.catalog import ToolCatalog
from governor_core.policy.names import QualifiedTool
from governor_core.ports.domain import DomainPack
from governor_core.telemetry import OutcomeTelemetry
from governor_core.types.json import JsonObject
from governor_example.pack import ExamplePack, tool_catalog
from governor_testkit.contracts import DomainPackContract
from governor_testkit.contracts.telemetry import OutcomeTelemetryContract


class TestExamplePack(DomainPackContract):
    @pytest.fixture
    def domain_pack(self) -> DomainPack:
        return ExamplePack()

    @pytest.fixture
    def tool_catalog(self) -> ToolCatalog:
        return tool_catalog()

    @pytest.fixture
    def control_plane(self, domain_pack: DomainPack) -> frozenset[QualifiedTool]:
        return control_plane_tools(domain_pack.engine_profile())


class TestExampleOutcomeTelemetry(OutcomeTelemetryContract):
    @pytest.fixture
    def outcome_telemetry(self) -> OutcomeTelemetry:
        return ExamplePack().outcome_telemetry()

    @pytest.fixture
    def outcomes(self) -> list[JsonObject]:
        return [
            {
                "notes": 2,
                "has_draft": True,
                "score": 1.0,
                "best_visit_score": 1.0,
                "target_score": 0.75,
                "reached_target": True,
            },
            {
                "notes": 0,
                "has_draft": False,
                "score": None,
                "best_visit_score": None,
                "target_score": 0.75,
                "reached_target": False,
            },
        ]
