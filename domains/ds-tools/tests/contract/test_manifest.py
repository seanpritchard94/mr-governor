"""The served manifest is the domain pack's ds-tools catalog (1.3's stand-in, ``pack/tools.py``).

The pack compiles roles from :data:`DS_TOOLS_CATALOG`, so a tool ds-tools
served that the catalog lacks could never be granted, and a tool the catalog
names that ds-tools did not serve would be granted but fail. The test reads
the manifest from ``tools/list``, through the kit's marks, as a gateway or
catalog build does. The only tools beyond the pack's catalog are the kit's
two read-only standard tools, which no role holds, so the gateway denies them.
"""

from __future__ import annotations

import asyncio

from governor_data_science.pack import RESTORE_SKIP_KEYS
from governor_data_science.pack.tools import DS_TOOLS_CATALOG, TARGET
from governor_ds_tools.registry import TOOLS
from governor_mcp_kit.protocol import LEDGER_SUMMARY_TOOL, LIST_JOBS_TOOL
from governor_mcp_kit.server import KitServer, catalog_from_listing

KIT_READ_TOOLS = {f"{TARGET}/{LIST_JOBS_TOOL}", f"{TARGET}/{LEDGER_SUMMARY_TOOL}"}


def _served(kit: KitServer) -> dict[str, bool]:
    catalog = catalog_from_listing(TARGET, kit.listing())
    return {str(tool.name): tool.engine_only for tool in catalog.tools}


def test_the_manifest_is_the_packs_catalog_with_engine_only_marks(kit: KitServer) -> None:
    expected = {str(tool.name): tool.engine_only for tool in DS_TOOLS_CATALOG.tools}
    served = _served(kit)
    assert len(expected) == 86
    assert {name: served[name] for name in expected if name in served} == expected
    assert set(served) - set(expected) == KIT_READ_TOOLS
    assert not any(served[name] for name in KIT_READ_TOOLS)


def test_every_governor_tool_is_served(kit: KitServer) -> None:
    served = _served(kit)
    assert len(TOOLS) == 73
    assert {f"{TARGET}/{tool.name}" for tool in TOOLS} <= set(served)


def test_every_key_the_start_up_load_sets_is_skipped_on_restore(kit: KitServer) -> None:
    # A restore must leave the new run's launch-time keys alone (plan 1.9).
    loaded = {key for key in asyncio.run(kit.ledger.list_keys()) if key.startswith("_config")}
    assert loaded
    assert loaded <= RESTORE_SKIP_KEYS
