"""mr-governor ToolServerLauncher adapter: each run's tool server as its own Docker container."""

from importlib.metadata import version

from governor_launcher_docker.docker_api import DockerEngine, DockerError, HttpDockerEngine
from governor_launcher_docker.gateway import AgentgatewayRegistrar, GatewayError, GatewayRegistrar
from governor_launcher_docker.launcher import DockerLauncher, container_name, network_alias
from governor_launcher_docker.options import DockerLauncherOptions

__version__ = version("governor-launcher-docker")

__all__ = [
    "AgentgatewayRegistrar",
    "DockerEngine",
    "DockerError",
    "DockerLauncher",
    "DockerLauncherOptions",
    "GatewayError",
    "GatewayRegistrar",
    "HttpDockerEngine",
    "__version__",
    "container_name",
    "network_alias",
]
