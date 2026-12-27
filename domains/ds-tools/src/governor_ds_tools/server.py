"""The ds-tools MCP server: every data-science tool as a native MCP tool on the kit.

:func:`build_server` is the composition root's half that needs no I/O: it
registers every tool of :mod:`~governor_ds_tools.registry` by its mode, the
engine-only tools of :mod:`~governor_ds_tools.engine_tools`, and the DS
ledger-summary renderers. :func:`serve` loads the dataset from the launch
options and serves the server over HTTPS (the container's entrypoint,
``python -m governor_ds_tools``).

The summary renderers are GOVERNOR's ``StateLedger.summary`` special cases,
which the kit left to the domain (record 0006): the README shows only its
file name and length, and a stale ``best_model`` carries its stale reason.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from governor_mcp_kit.http import ServeSettings
from governor_mcp_kit.http import serve as serve_http
from governor_mcp_kit.jobs import JobManager
from governor_mcp_kit.ledger import DEFAULT_RENDERERS, StateLedger, SummaryContext
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.schemas import ToolOutput
from governor_mcp_kit.server import KitServer, ToolContext

from governor_ds_tools import __version__
from governor_ds_tools.dispatch import run_in_child, run_tool
from governor_ds_tools.engine_tools import register_engine_tools
from governor_ds_tools.loading import load_initial
from governor_ds_tools.registry import TOOLS, DsTool, Mode
from governor_ds_tools.settings import LaunchSettings

__all__ = [
    "SERVER_NAME",
    "build_server",
    "readme_renderer",
    "serve",
    "stale_best_model_renderer",
]

logger = logging.getLogger(__name__)

SERVER_NAME = "ds-tools"

# Any: ledger values are arbitrary Python objects.


def readme_renderer(key: str, value: Any, context: SummaryContext) -> str | None:
    """``_config_readme`` as its file name and length, never its text."""
    if key != "_config_readme" or not isinstance(value, Mapping):
        return None
    path = str(value.get("path", "?"))
    text = str(value.get("text", ""))
    return f"  {key} ({type(value).__name__}): {Path(path).name} ({len(text)} chars)"


def stale_best_model_renderer(key: str, value: Any, context: SummaryContext) -> str | None:
    """``best_model`` with its stale reason, when an FE change has made it stale."""
    if key != "best_model":
        return None
    reason = context.values.get("_best_model_stale_reason")
    if not reason:
        return None
    return (
        f"  {key} ({type(value).__name__}): [STALE: {reason}] retrain a fit_* call "
        "before using for evaluation or final training"
    )


DS_RENDERERS = (readme_renderer, stale_best_model_renderer, *DEFAULT_RENDERERS)


def _register(kit: KitServer, tool: DsTool) -> None:
    async def call(ctx: ToolContext, params: Any) -> ToolOutput:
        return await run_tool(tool, ctx.ledger, params, ctx.progress)

    if tool.mode is Mode.CHILD:
        kit.child_tool(
            run_in_child,
            params=tool.params,
            description=tool.description,
            reads_all=True,
            name=tool.name,
        )
    elif tool.mode is Mode.THREAD:
        kit.job_tool(params=tool.params, description=tool.description, name=tool.name)(call)
    elif tool.mode is Mode.ENGINE:
        kit.engine_tool(params=tool.params, description=tool.description, name=tool.name)(call)
    else:
        kit.tool(
            params=tool.params,
            description=tool.description,
            name=tool.name,
            fenced=tool.mode is not Mode.READ,
        )(call)


def build_server(
    settings: LaunchSettings,
    *,
    ledger: StateLedger | None = None,
    jobs: JobManager | None = None,
    files: RunFiles | None = None,
) -> KitServer:
    """The ds-tools server for one run, with an empty ledger unless one is given."""
    if jobs is None:
        jobs = (
            JobManager(max_job_duration=settings.job_timeout)
            if settings.job_timeout is not None
            else JobManager()
        )
    kit = KitServer(
        SERVER_NAME,
        ledger=ledger if ledger is not None else StateLedger(renderers=DS_RENDERERS),
        jobs=jobs,
        files=files,
        version=__version__,
        instructions="Data-science tools over the run's state ledger.",
    )
    for tool in TOOLS:
        _register(kit, tool)
    register_engine_tools(kit, settings)
    return kit


async def load(kit: KitServer, settings: LaunchSettings) -> None:
    """Load the run's dataset into the server's ledger (GOVERNOR's start-up preload)."""
    entries = await asyncio.to_thread(load_initial, settings)
    await kit.ledger.put_many(entries)
    logger.info("Loaded %d ledger entries from %s", len(entries), settings.data_path)


async def _main(settings: LaunchSettings, serve_settings: ServeSettings) -> None:
    kit = build_server(settings)
    await load(kit, settings)
    await serve_http(kit, serve_settings)


def serve() -> None:
    """The container's entrypoint: load the dataset, then serve HTTPS until stopped.

    The run's ``RunStore`` is not wired yet: checkpoints are refused until the
    launcher and run store (1.9) mount it.
    """
    logging.basicConfig(level=logging.INFO)
    settings = LaunchSettings()  # type: ignore[call-arg]  # data_path comes from the environment
    asyncio.run(_main(settings, ServeSettings()))
