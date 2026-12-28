"""The ``launcher-docker`` adapter's options (``GOVERNOR_LAUNCHER__OPTIONS``)."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    PositiveFloat,
    model_validator,
)

from governor_core.policy.names import TARGET_PATTERN
from governor_core.types.json import JsonObject

__all__ = [
    "DockerLauncherOptions",
    "GatewayOptions",
    "MountKind",
    "MountSpec",
    "NetworkOptions",
    "RunStoreMount",
    "SharedTarget",
]

_ABSOLUTE = r"^/"


class MountKind(StrEnum):
    VOLUME = "volume"
    BIND = "bind"


class MountSpec(BaseModel):
    """A mount every launched container gets: certificates, the datasets volume."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: MountKind = MountKind.VOLUME
    source: str = Field(min_length=1)
    """A volume name, or for ``bind`` an absolute path on the Docker host."""
    target: str = Field(pattern=_ABSOLUTE)
    read_only: bool = True
    subpath: str | None = None
    """For a volume: mount only this directory of it (Docker Engine API 1.45+)."""

    @model_validator(mode="after")
    def _subpath_only_for_volumes(self) -> Self:
        if self.subpath is not None and self.kind is not MountKind.VOLUME:
            raise ValueError("subpath applies only to volume mounts")
        return self


class RunStoreMount(BaseModel):
    """Where the ``RunStore`` volume is, for the engine and for the launched container.

    ``local_root`` is the volume as the engine itself mounts it, so the
    launcher can create the run's own directories before mounting them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    volume: str = Field(min_length=1)
    local_root: str = Field(pattern=_ABSOLUTE)
    container_root: str = Field(default="/runstore", pattern=_ABSOLUTE)


class NetworkOptions(BaseModel):
    """Each launch gets a bridge network of its own (plan 2.5).

    The network is named as the container (``mrg-<target>-<run_id>``), and
    only the container and the gateway join it, so no other container (the
    worker, another run's tool server) has a route to the tool server, and
    the tool server has a route only to the gateway. The gateway must bind
    its listeners to addresses on other networks, so that the tool server
    finds nothing listening on the gateway's address on this one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    gateway_container: str = Field(min_length=1)
    """The gateway's container name or id, which the launcher attaches to each network."""
    internal: bool = True
    """No route out of the network either, so the tool server cannot reach the internet."""


class SharedTarget(BaseModel):
    """A long-lived MCP target that joins the endpoint of each run that names it (plan 8.2, records 0019 and 0026).

    The launcher starts nothing for it: the deployment runs it (the compose
    stack runs memory-service this way, plan 4.4, and the research domain's
    ``fetch``). When a run's launched target registers, every shared target
    the launch request names (``LaunchRequest.shared_targets``: the targets
    the run's domain calls, decision record 0026) is registered on the same
    endpoint, in the same admin write, and when the run's last launched target
    is removed, they are removed too. A shared target the request does not
    name never joins, so one deployment can run shared targets for several
    domains and each domain's runs see only their own. Which roles may call
    its tools is still the domain's compiled policy, as for any target.

    ``policies`` are the target's own agentgateway policies, such as its
    ``backendTLS`` and a ``backendAuth`` that brokers its credential (a file
    reference, so the secret stays in the gateway's mounts and never passes
    through the engine). ``target_policies`` do not apply to it: they are for
    the launched tool servers.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=f"^{TARGET_PATTERN.pattern}$")
    url: HttpUrl
    """The target's MCP URL as the gateway reaches it, for example ``https://fetch:8443/mcp``."""
    policies: JsonObject = Field(default_factory=dict)


class GatewayOptions(BaseModel):
    """agentgateway's admin API and MCP listener (decision record 0001).

    The admin API has no authentication, so only the engine may reach it
    (plan 2.5): the compose stack serves it on a Unix socket in a volume only
    the gateway and the engine mount (``admin_socket``), and ``admin_url``
    then only names the host in the requests. ``mcp_url`` is the listener's base
    URL as workers reach it; the run's endpoint is ``<mcp_url>/runs/<run>/mcp``.
    ``target_policies`` are copied into every target the launcher registers
    (for example the backend TLS settings that the compose stack chooses).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    admin_url: HttpUrl
    admin_socket: str | None = Field(default=None, pattern=_ABSOLUTE)
    """The admin API's Unix socket; ``admin_url`` over TCP otherwise."""
    mcp_url: HttpUrl
    ca_file: str | None = None
    """A CA bundle for the MCP listener's certificate; the system store otherwise."""
    target_policies: JsonObject = Field(default_factory=dict)
    shared_targets: tuple[SharedTarget, ...] = ()
    """Targets joined to the endpoints of the runs that name them (:class:`SharedTarget`)."""
    ready_timeout_seconds: PositiveFloat = 30.0

    @model_validator(mode="after")
    def _shared_names_are_unique(self) -> Self:
        names = [t.name for t in self.shared_targets]
        if len(set(names)) != len(names):
            raise ValueError(f"shared targets repeat a name: {names}")
        return self


class DockerLauncherOptions(BaseModel):
    """Everything the launcher needs to start a run's tool server."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    docker_socket: str = Field(default="/var/run/docker.sock", pattern=_ABSOLUTE)
    api_version: str = Field(default="v1.45", pattern=r"^v1\.\d+$")
    """1.45 is the first Engine API with volume subpaths, which the run-store mounts use."""
    network: NetworkOptions
    """The network each launch gets, which the gateway reaches the container on."""
    scheme: str = Field(default="https", pattern=r"^https?$")
    port: int = Field(default=8443, ge=1, le=65535)
    mcp_path: str = Field(default="/mcp", pattern=_ABSOLUTE)
    env: dict[str, str] = Field(default_factory=dict)
    """Environment for every launched container, such as its TLS settings."""
    mounts: tuple[MountSpec, ...] = ()
    run_store: RunStoreMount
    gateway: GatewayOptions
    health_timeout_seconds: PositiveFloat = 120.0
    poll_interval_seconds: PositiveFloat = 0.5
    stop_timeout_seconds: int = Field(default=10, ge=0)
