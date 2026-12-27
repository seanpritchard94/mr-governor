"""The example pack passes the ``DomainPack`` contract: it is the suite's reference pack (plan 1.10)."""

import pytest

from governor_core.engine.profile import control_plane_tools
from governor_core.policy.catalog import ToolCatalog
from governor_core.policy.names import QualifiedTool
from governor_core.ports.domain import DomainPack
from governor_example.pack import ExamplePack, tool_catalog
from governor_testkit.contracts import DomainPackContract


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
