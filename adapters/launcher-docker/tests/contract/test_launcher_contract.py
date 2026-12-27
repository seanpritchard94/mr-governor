"""The ``ToolServerLauncher`` contract, against the real adapter over fake Docker and gateway APIs."""

from pathlib import Path

import pytest

from governor_core.ports.launcher import ToolServerLauncher
from governor_launcher_docker.fakes import FakeAgentgateway, FakeDocker, build_launcher
from governor_testkit.contracts.launcher import CONTRACT_IMAGE, ToolServerLauncherContract


class TestDockerLauncher(ToolServerLauncherContract):
    @pytest.fixture
    def launcher(self, tmp_path: Path) -> ToolServerLauncher:
        docker = FakeDocker()
        # A local build: its digest is its image id, under the contract image's name.
        docker.add_image(CONTRACT_IMAGE.repository, CONTRACT_IMAGE.digest)
        return build_launcher(docker, FakeAgentgateway(), run_store_root=str(tmp_path))
