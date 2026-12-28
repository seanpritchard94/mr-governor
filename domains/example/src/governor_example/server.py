"""The example domain's tool-server entrypoint: ``python -m governor_example.server``.

The composition root of the example domain's tool-server image. It reads
the environment the engine's Docker launcher sets (plan 1.9, decision
record 0007), the same variables ds-tools reads, plus the kit's ``MRG_MCP_*``
serve settings, builds the server, and serves it over HTTPS (plain HTTP only
when ``MRG_MCP_INSECURE_PLAINTEXT`` asks for it, for local tests). The health
check is the kit's probe, ``python -m governor_mcp_kit.healthcheck``.

- ``MRG_RUN_ID``: the run, checked as the core checks every run id.
- ``MRG_TARGET``: which of the image's two servers to run: ``notes`` (plan
  1.10) or ``library`` (the research domain's server, plan 8.2).
- ``MRG_LAUNCH_OPTIONS``: the run's launch options as one JSON object,
  :class:`~governor_example.config.LaunchOptions` (``topic`` and ``facts``)
  for ``notes``, :class:`~governor_example.config.ResearchOptions`
  (``corpus``, ``question``, ``key_points``) for ``library``.
- ``MRG_CORPUS_ROOT`` and ``MRG_CORPUS_BASE_URL`` (``library`` only): where
  the corpora are mounted (``/datasets/research`` by default, the datasets
  volume the launcher mounts read-only) and where ``corpus-web`` serves them
  (``https://corpus-web:8443``), which makes each document's URL.
- ``MRG_RUN_STORE_ROOT``: where the launcher mounted the run store; the
  server's checkpoints go there through ``runstore-fs`` (found by its entry
  point, so this package never imports the adapter).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from governor_core.ports.run_store import RUN_STORE_PORT
from governor_core.registry import Registry
from governor_core.types.ids import RunId
from governor_core.types.json import JsonObject
from governor_example import library, tools
from governor_example.config import LaunchOptions, ResearchOptions
from governor_example.corpus import Corpus
from governor_mcp_kit.http import ServeSettings, serve
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.server import KitServer

__all__ = ["RUN_STORE_ADAPTER", "ContainerSettings", "build", "main", "run_files"]

RUN_STORE_ADAPTER = "fs"
"""The ``governor.run_store`` adapter the container uses: ``runstore-fs`` on the mounted root."""


class ContainerSettings(BaseSettings):
    """The environment the launcher sets (``MRG_*``)."""

    # extra="ignore": the kit's own MRG_MCP_* variables share the prefix.
    model_config = SettingsConfigDict(env_prefix="MRG_", extra="ignore", frozen=True)

    run_id: RunId
    target: Literal["notes", "library"]
    launch_options: JsonObject
    """Validated by the target's own model in :func:`build`."""
    run_store_root: Path
    corpus_root: Path = Path("/datasets/research")
    corpus_base_url: str = "https://corpus-web:8443"


def run_files(container: ContainerSettings) -> RunFiles:
    """The run's files on the run store the launcher mounted.

    The run store fails closed, so a missing root stops the container at start.
    """
    store = Registry(RUN_STORE_PORT).create(
        RUN_STORE_ADAPTER, {"root": str(container.run_store_root)}
    )
    return RunFiles(store, container.run_id)


def build(container: ContainerSettings, files: RunFiles | None = None) -> KitServer:
    """The server ``MRG_TARGET`` names, over its own launch options.

    Unknown launch options and a missing or malformed corpus stop the
    container at start (a ``ValidationError`` or ``CorpusError``).
    """
    if container.target == tools.TARGET:
        return tools.build_server(
            LaunchOptions.model_validate(container.launch_options), files=files
        )
    options = ResearchOptions.model_validate(container.launch_options)
    corpus = Corpus.load(container.corpus_root, options.corpus, container.corpus_base_url)
    return library.build_library(options, corpus, files=files)


def main() -> None:
    container = ContainerSettings()  # fields come from the environment
    kit = build(container, files=run_files(container))
    asyncio.run(serve(kit, ServeSettings()))


if __name__ == "__main__":
    main()
