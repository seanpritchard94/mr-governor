"""A checkpoint round trip through the MCP kit on the file-system store.

The kit's ``save_checkpoint`` writes into the run's checkpoint tree and
returns the hash of the bytes it wrote; ``load_checkpoint`` in a new run's
server checks that hash and restores every key except the new run's
configuration. This shows, on the real store, that a restore never brings
back a launch-option key such as ``_config_results_dir`` (review queue, open
finding 13) or a seeded key, while tool state under the same prefix does
come back.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

from mcp import Client

from governor_core.ports.run_store import StoredRef, StoreTree
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.server import KitServer
from governor_runstore_fs import FsRunStore

LAUNCH_OPTION_KEYS = ("_config_results_dir",)
SEEDED_KEYS = ("_config_target_col", "_config_goal")
SKIP_KEYS = sorted(LAUNCH_OPTION_KEYS + SEEDED_KEYS)


async def _call(kit: KitServer, tool: str, **arguments: Any) -> dict[str, Any]:
    async with Client(kit.server) as client:
        result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return dict(result.structured_content)


def test_a_restore_never_brings_back_the_new_runs_configuration(tmp_path: Path) -> None:
    store = FsRunStore(tmp_path)
    old = KitServer("ds-tools", files=RunFiles(store, "run-old"))
    new = KitServer("ds-tools", files=RunFiles(store, "run-new"))

    async def body() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        await old.ledger.put_many(
            {
                "dataset": [1, 2, 3],
                "_config_results_dir": "results/run-old",
                "_config_target_col": "old_target",
                "_config_goal": "regression",
                "_config_resampled": True,
            }
        )
        saved = await _call(old, "save_checkpoint", phase="Cleaning", phase_index=0, visit=0)
        await new.ledger.put_many(
            {
                "_config_results_dir": "results/run-new",
                "_config_target_col": "new_target",
                "_config_goal": "classification",
            }
        )
        loaded = await _call(
            new,
            "load_checkpoint",
            run_id="run-old",
            name=saved["name"],
            sha256=saved["sha256"],
            skip_keys=SKIP_KEYS,
        )
        values = {key: await new.ledger.get(key) for key in await new.ledger.list_keys()}
        return saved, loaded, values

    saved, loaded, values = asyncio.run(body())
    written = asyncio.run(
        store.read(StoredRef(run_id="run-old", tree=StoreTree.CHECKPOINTS, name=saved["name"]))
    )
    assert hashlib.sha256(written).hexdigest() == saved["sha256"]
    assert sorted(loaded["skipped"]) == SKIP_KEYS
    assert values["_config_results_dir"] == "results/run-new"
    assert values["_config_target_col"] == "new_target"
    assert values["_config_goal"] == "classification"
    # Tool state under the same prefix, and the data, come back.
    assert values["_config_resampled"] is True
    assert values["dataset"] == [1, 2, 3]
