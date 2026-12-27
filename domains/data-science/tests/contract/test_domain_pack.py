"""The data-science pack passes the ``DomainPack`` contract."""

from __future__ import annotations

import pytest

from governor_core.ports.domain import DomainPack
from governor_data_science.pack import DataSciencePack
from governor_testkit.contracts.domain import DomainPackContract


class TestDataSciencePack(DomainPackContract):
    @pytest.fixture
    def domain_pack(self) -> DomainPack:
        return DataSciencePack()
