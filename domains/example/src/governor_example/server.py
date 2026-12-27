"""The ``notes`` container's entrypoint: ``python -m governor_example.server``.

The composition root of the example domain's tool-server image. It reads
the environment the engine's Docker launcher sets (plan 1.9, decision
record 0007), the same variables ds-tools reads, plus the kit's ``MRG_MCP_*``
serve settings, builds the server, and serves it over HTTPS (plain HTTP only
when ``MRG_MCP_INSECURE_PLAINTEXT`` asks for it, for local tests). The health
check is the kit's probe, ``python -m governor_mcp_kit.healthcheck``.

- ``MRG_RUN_ID``: the run, checked as the core checks every run id.
- ``MRG_TARGET``: must be ``notes``, the target this image serves.
- ``MRG_LAUNCH_OPTIONS``: the run's launch options as one JSON object,
  :class:`~governor_example.config.LaunchOptions` (``topic`` and ``facts``).
- ``MRG_RUN_STORE_ROOT``: where the launcher mounted the run store; the
  server's checkpoints go there through ``runstore-fs`` (found by its entry
  point, so this package never imports the adapter).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from governor_core.ports.run_store import RUN_STORE_PORT
from governor_core.registry import Registry
from governor_core.types.ids import RunId
from governor_example.config import LaunchOptions
from governor_example.tools import TARGET, build_server
from governor_mcp_kit.http import ServeSettings, serve
from governor_mcp_kit.run_files import RunFiles

__all__ = ["RUN_STORE_ADAPTER", "ContainerSettings", "main", "run_files"]

RUN_STORE_ADAPTER = "fs"
"""The ``governor.run_store`` adapter the container uses: ``runstore-fs`` on the mounted root."""


class ContainerSettings(BaseSettings):
    """The environment the launcher sets (``MRG_*``)."""

    # extra="ignore": the kit's own MRG_MCP_* variables share the prefix.
    model_config = SettingsConfigDict(env_prefix="MRG_", extra="ignore", frozen=True)

    run_id: RunId
    target: Annotated[str, Field(min_length=1)]
    launch_options: LaunchOptions
    run_store_root: Path


def run_files(container: ContainerSettings) -> RunFiles:
    """The run's files on the run store the launcher mounted.

    The run store fails closed, so a missing root stops the container at start.
    """
    store = Registry(RUN_STORE_PORT).create(
        RUN_STORE_ADAPTER, {"root": str(container.run_store_root)}
    )
    return RunFiles(store, container.run_id)


def main() -> None:
    container = ContainerSettings()  # fields come from the environment
    if container.target != TARGET:
        raise SystemExit(f"MRG_TARGET is {container.target!r}; this image serves {TARGET!r}")
    kit = build_server(container.launch_options, files=run_files(container))
    asyncio.run(serve(kit, ServeSettings()))


if __name__ == "__main__":
    main()
