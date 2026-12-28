"""The ``governor.tool_server_launcher`` entry point: ``docker = "governor_launcher_docker.loader:load"``."""

from __future__ import annotations

import asyncio
import time

from governor_core.ports.launcher import ToolServerLauncher
from governor_core.registry import AdapterOptions, parse_options
from governor_launcher_docker.docker_api import HttpDockerEngine
from governor_launcher_docker.gateway import AgentgatewayRegistrar
from governor_launcher_docker.launcher import DockerLauncher
from governor_launcher_docker.options import DockerLauncherOptions

__all__ = ["load"]


def load(options: AdapterOptions) -> ToolServerLauncher:
    """Build a :class:`DockerLauncher` on the daemon's socket and agentgateway's admin API."""
    parsed = parse_options(DockerLauncherOptions, options)
    gateway = parsed.gateway
    return DockerLauncher(
        parsed,
        docker=HttpDockerEngine(socket_path=parsed.docker_socket, api_version=parsed.api_version),
        gateway=AgentgatewayRegistrar(
            admin_url=gateway.admin_url,
            admin_socket=gateway.admin_socket,
            mcp_url=gateway.mcp_url,
            target_policies=gateway.target_policies,
            shared_targets=gateway.shared_targets,
            ready_timeout=gateway.ready_timeout_seconds,
            verify=gateway.ca_file if gateway.ca_file is not None else True,
            clock=time.monotonic,
            sleep=asyncio.sleep,
        ),
        clock=time.monotonic,
        sleep=asyncio.sleep,
    )
