"""The ``ToolServerLauncher`` contract: launch returns a ready target for the
request's run, and remove is idempotent."""

from __future__ import annotations

import pytest

from governor_core.ports.launcher import ImageRef, LaunchedTarget, LaunchRequest, ToolServerLauncher
from governor_testkit.contracts._support import run

__all__ = ["CONTRACT_IMAGE", "ToolServerLauncherContract", "launch_request"]

CONTRACT_IMAGE = ImageRef(repository="mr-governor/contract-tools", digest="sha256:" + "0" * 64)
"""The adapter's fixture must be able to start this image (a real adapter
tags a small test image with this name, or maps it to one)."""


def launch_request(run_id: str = "contract-run") -> LaunchRequest:
    return LaunchRequest(run_id=run_id, target="contract", image=CONTRACT_IMAGE)


class ToolServerLauncherContract:
    @pytest.fixture
    def launcher(self) -> ToolServerLauncher:
        raise NotImplementedError("override launcher")

    def test_satisfies_the_protocol(self, launcher: ToolServerLauncher) -> None:
        assert isinstance(launcher, ToolServerLauncher)

    def test_launch_returns_the_requested_run_and_target(
        self, launcher: ToolServerLauncher
    ) -> None:
        async def go() -> LaunchedTarget:
            launched = await launcher.launch(launch_request())
            await launcher.remove(launched)
            return launched

        launched = run(go())
        assert launched.run_id == "contract-run"
        assert launched.target == "contract"
        assert launched.handle

    def test_each_run_gets_its_own_target(self, launcher: ToolServerLauncher) -> None:
        async def go() -> tuple[LaunchedTarget, LaunchedTarget]:
            first = await launcher.launch(launch_request("contract-a"))
            second = await launcher.launch(launch_request("contract-b"))
            await launcher.remove(first)
            await launcher.remove(second)
            return first, second

        first, second = run(go())
        assert first.handle != second.handle

    def test_remove_is_idempotent(self, launcher: ToolServerLauncher) -> None:
        async def go() -> None:
            launched = await launcher.launch(launch_request())
            await launcher.remove(launched)
            await launcher.remove(launched)

        run(go())
