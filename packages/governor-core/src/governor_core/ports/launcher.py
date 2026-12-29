"""The ``ToolServerLauncher`` port: a run's stateful tool servers (architecture 7.1).

``launch`` starts a per-run target from the image digest the pinned catalog
approved, with the run's launch options, waits until it is ready, and
registers it with the gateway under the run's id. Only then does it return:
the caller may hand the endpoint to a worker straight away. ``remove``
deregisters and stops it, and is idempotent, so the engine can call it on
every path that ends a run.

A domain may also call targets it does not launch: long-lived servers the
deployment runs, such as a third-party server or memory-service. The engine
names them in each request's ``shared_targets`` (every target the domain's
roles name that its profile does not launch), so an adapter that joins such
targets to a run's endpoint joins only the ones this domain uses (decision
record 0026, leak 2). How a deployment configures them is the adapter's
business.

What "ready" means is the adapter's business. For agentgateway (decision
record 0001) it is ``initialize`` returning 200 on the run's endpoint with a
token for that run, and 403 with a token for another run: the request's
``probe`` tokens, which the engine mints for each launch (plan 2.3).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, field_validator

from governor_core.fail_mode import FailMode
from governor_core.policy.names import TARGET_PATTERN
from governor_core.registry import Port
from governor_core.types.ids import RunId
from governor_core.types.json import JsonObject

__all__ = [
    "TOOL_SERVER_LAUNCHER_PORT",
    "ImageRef",
    "LaunchError",
    "LaunchRequest",
    "LaunchedTarget",
    "ProbeTokens",
    "StubToolServerLauncher",
    "ToolServerLauncher",
]

_TARGET = f"^{TARGET_PATTERN.pattern}$"


class ImageRef(BaseModel):
    """A container image pinned by digest. The launcher never starts a tag."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    repository: str = Field(min_length=1)
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    def __str__(self) -> str:
        return f"{self.repository}@{self.digest}"


class ProbeTokens(BaseModel):
    """Two tokens for the readiness probe: ``own`` for the launch's run, which the
    run's endpoint must accept, and ``foreign`` for another run, which it must refuse.

    Only the engine holds them; the launcher sends them to the gateway alone.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    own: SecretStr
    foreign: SecretStr


class LaunchRequest(BaseModel):
    """Start one per-run target. ``options`` are the domain's launch options
    (for ds-tools: the dataset location and the job timeout)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    target: str = Field(pattern=_TARGET)
    image: ImageRef
    options: JsonObject = Field(default_factory=dict)
    probe: ProbeTokens | None = None
    """Tokens for the readiness probe; a gateway that checks tokens needs them."""
    shared_targets: frozenset[str] = frozenset()
    """Targets the run's domain calls but no launch starts. An adapter that
    joins deployment-run targets to the run's endpoint joins only these."""

    @field_validator("shared_targets")
    @classmethod
    def _shared_names(cls, names: frozenset[str]) -> frozenset[str]:
        bad = sorted(n for n in names if not TARGET_PATTERN.fullmatch(n))
        if bad:
            raise ValueError(f"shared targets are not target names: {bad}")
        return names


class LaunchedTarget(BaseModel):
    """A ready, registered target. ``handle`` is the adapter's own id for it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    target: str = Field(pattern=_TARGET)
    endpoint: HttpUrl
    """The gateway endpoint that routes to this run's targets."""
    handle: str = Field(min_length=1)


class LaunchError(Exception):
    """A target failed to start, become ready or register. The run cannot start."""


@runtime_checkable
class ToolServerLauncher(Protocol):
    async def launch(self, request: LaunchRequest) -> LaunchedTarget: ...

    async def remove(self, target: LaunchedTarget) -> None:
        """Deregister and stop ``target``. Removing it twice is not an error."""
        ...


class StubToolServerLauncher:
    """Starts nothing; returns a placeholder endpoint and tracks what is "running"."""

    def __init__(self) -> None:
        self.running: dict[str, LaunchedTarget] = {}

    async def launch(self, request: LaunchRequest) -> LaunchedTarget:
        handle = f"{request.run_id}/{request.target}"
        target = LaunchedTarget(
            run_id=request.run_id,
            target=request.target,
            endpoint=HttpUrl(f"http://gateway.invalid/runs/{request.run_id}/mcp"),
            handle=handle,
        )
        self.running[handle] = target
        return target

    async def remove(self, target: LaunchedTarget) -> None:
        self.running.pop(target.handle, None)


TOOL_SERVER_LAUNCHER_PORT = Port[ToolServerLauncher](
    name="tool_server_launcher", fail_mode=FailMode.CLOSED
)
"""Run isolation depends on it, so it has no "off" mode."""
