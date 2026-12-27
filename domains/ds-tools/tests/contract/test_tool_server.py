"""ds-tools meets the kit's tool-server contract (``governor_testkit.contracts.tool_server``)."""

from __future__ import annotations

import pytest

from governor_mcp_kit.server import KitServer
from governor_testkit.contracts.tool_server import KitToolServerContract


class TestDsTools(KitToolServerContract):
    @pytest.fixture
    def fenced_call(self) -> tuple[str, dict[str, object]]:
        return "get_stats", {"dataset": "dataset"}

    @pytest.fixture
    def kit(self, kit: KitServer) -> KitServer:
        return kit
