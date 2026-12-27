"""A restore never brings back the new run's configuration (plan 1.4 and 1.9, open finding 13).

The engine sends the pack's ``restore_skip_keys`` with every
``load_checkpoint``. Here a checkpoint taken by one run's MCP kit server on
the file-system run store is restored into the next run's server with that
list: every ``_config_*`` key that the start-up load, the launch options or
the seeding tool set keeps the new run's value, and tool state under the
same prefix comes back.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from mcp import Client

from governor_data_science.pack import DataSciencePack
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.server import KitServer
from governor_runstore_fs import FsRunStore

LAUNCH_OPTION_KEYS = frozenset({"_config_results_dir"})
"""Keys ds-tools sets from its launch options (GOVERNOR's ``--results-dir``)."""
TOOL_STATE = {
    "_config_resampled": True,
    "_config_augmented": True,
    "_config_log_transformed_cols": ["fare"],
}


async def _call(kit: KitServer, tool: str, **arguments: Any) -> dict[str, Any]:
    async with Client(kit.server) as client:
        result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return dict(result.structured_content)


def test_the_packs_skip_list_keeps_the_new_runs_configuration(tmp_path: Path) -> None:
    skip = DataSciencePack().engine_profile().restore_skip_keys
    assert LAUNCH_OPTION_KEYS <= skip
    assert not skip & TOOL_STATE.keys()

    store = FsRunStore(tmp_path)
    old = KitServer("ds-tools", files=RunFiles(store, "run-old"))
    new = KitServer("ds-tools", files=RunFiles(store, "run-new"))

    async def body() -> dict[str, Any]:
        await old.ledger.put_many({key: f"old {key}" for key in skip} | TOOL_STATE)
        saved = await _call(old, "save_checkpoint", phase="Cleaning", phase_index=0, visit=0)
        await new.ledger.put_many({key: f"new {key}" for key in skip})
        await _call(
            new,
            "load_checkpoint",
            run_id="run-old",
            name=saved["name"],
            sha256=saved["sha256"],
            skip_keys=sorted(skip),
        )
        return {key: await new.ledger.get(key) for key in await new.ledger.list_keys()}

    values = asyncio.run(body())
    assert {key: values[key] for key in skip} == {key: f"new {key}" for key in skip}
    assert {key: values[key] for key in TOOL_STATE} == TOOL_STATE
