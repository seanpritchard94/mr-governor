"""The ``notes`` container's entrypoint: ``python -m governor_example.server``.

The composition root of the example domain's tool-server image. It reads
the run's launch options and the kit's ``MRG_MCP_*`` serve settings from the
environment, builds the server, and serves it over HTTPS (plain HTTP only
when ``MRG_MCP_INSECURE_PLAINTEXT`` asks for it, for local tests). The
health check is the kit's probe, ``python -m governor_mcp_kit.healthcheck``.

Launch options (``MRG_EXAMPLE_*``): ``RUN_ID``, ``TOPIC`` and ``FACTS`` (a
JSON list of strings), the same fields as
:class:`~governor_example.config.LaunchOptions`, which the launcher (plan
1.9) will set from ``RunRequest.launch_options``.

Until the ``runstore-fs`` adapter lands (plan 1.9), checkpoints go to an
in-memory ``RunStore`` that lives as long as the container (review queue,
1.10).
"""

from __future__ import annotations

import asyncio

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from governor_core.ports.run_store import InMemoryRunStore
from governor_core.types.ids import RunId
from governor_example.config import Fact, LaunchOptions
from governor_example.tools import build_server
from governor_mcp_kit.http import ServeSettings, serve
from governor_mcp_kit.run_files import RunFiles

__all__ = ["ExampleServerSettings", "main"]


class ExampleServerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MRG_EXAMPLE_", extra="forbid", frozen=True)

    run_id: RunId
    topic: str = Field(min_length=1, max_length=200)
    facts: tuple[Fact, ...] = Field(default=(), max_length=100)

    def launch_options(self) -> LaunchOptions:
        return LaunchOptions(topic=self.topic, facts=self.facts)


def main() -> None:
    settings = ExampleServerSettings()  # read from MRG_EXAMPLE_*
    files = RunFiles(InMemoryRunStore(), settings.run_id)
    kit = build_server(settings.launch_options(), files=files)
    asyncio.run(serve(kit, ServeSettings()))


if __name__ == "__main__":
    main()
